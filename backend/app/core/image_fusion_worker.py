"""Frozen EfficientNet/OCR inference. Standalone, no app imports or networking."""
import hashlib, io, json, math, os, subprocess, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "models/candidates/image_combined_final/artifacts"
TESS = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
HASHES = {'fusion_classifier.joblib': '29f5d2d9a1c5e0da9611af2d4f7d360e6694c6f76092474b6775406e21738ed3', 'word_vectorizer.joblib': 'b06b1648dff338b64c92de3badac57256e1d1c36133a51002facadb5cd43b56e', 'char_vectorizer.joblib': '888956ace054346cc75bde9f81c93380dc3c87148d88d2c414f9c416da64150b', 'frozen_backbone.pt': '633719216744f8fb376d6c8b4e68efa86f53474274304e98b90fdeb27047ccb1', 'optimization_report.json': '99fe3c49407069bd11967ffd928432590c49cd55225d4aea4825f55d6d761241'}
THRESHOLD = 0.4254953337349451
MAX_BYTES = 20 * 1024 * 1024

def _no_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        raise PermissionError("Network disabled in image worker")
sys.addaudithook(_no_network)
ENG_HASH = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"

def req(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def infer(raw):
    import torch, torchvision, joblib, sklearn, numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError
    from scipy.sparse import csr_matrix, hstack
    from sklearn.preprocessing import normalize
    from sklearn.exceptions import InconsistentVersionWarning
    from torchvision import transforms
    from torchvision.models import efficientnet_b0
    warnings.simplefilter("error", InconsistentVersionWarning)
    versions = (torch.__version__, torchvision.__version__, sklearn.__version__)
    req(versions == ("2.14.1+cpu", "0.29.1+cpu", "1.6.1"), "Image package versions changed")
    from PIL import Image as PILImage
    if not 0 < len(raw) <= MAX_BYTES:
        return {"status": "invalid_image", "reason": "Invalid image byte size"}
    try:
        with PILImage.open(io.BytesIO(raw)) as im:
            if im.format not in ("PNG","JPEG","WEBP","BMP") or im.width*im.height > 30_000_000 or max(im.size)>10000 or getattr(im,"n_frames",1)!=1:
                return {"status":"invalid_image","reason":"Unsupported image format, animation or dimensions"}
            contained = ImageOps.contain(im.convert("RGB"), (384,384), method=Image.Resampling.BILINEAR)
    except (OSError, ValueError, UnidentifiedImageError, PILImage.DecompressionBombError):
        return {"status":"invalid_image","reason":"Image could not be decoded"}
    for name, expected in HASHES.items():
        req(sha(ART/name)==expected, "Artifact hash mismatch: "+name)
    meta=json.loads((ART/"integration_metadata.json").read_text(encoding="utf-8"))
    req(meta["candidate"]["threshold"]==THRESHOLD and meta["candidate"]["visual_share"]==.75 and meta["candidate"]["ocr_share"]==.25, "Fusion configuration mismatch")
    req(meta["class_mapping"]=={"0":"phishing","1":"legitimate"}, "Class mapping mismatch")
    req(meta["image_size"]==384 and meta["resize"]=="bilinear_contain" and meta["padding_rgb"]==[124,116,104] and meta["normalization_mean"]==[.485,.456,.406] and meta["normalization_std"]==[.229,.224,.225] and meta["ocr_engine"]=="tesseract" and meta["ocr_language"]=="eng" and meta["ocr_psm"]==11 and meta["visual_l2_normalization"] is True and meta["ocr_tfidf_l2_normalization"] is True, "Preprocessing mismatch")
    req(meta["production_approved"] is False, "Unexpected approval metadata")
    eng=TESS.parent/"tessdata/eng.traineddata"
    req(sha(eng)==ENG_HASH,"OCR language hash mismatch")
    env=os.environ.copy()
    env.update(OMP_THREAD_LIMIT="1",TESSDATA_PREFIX=str(eng.parent))
    ver=subprocess.run([str(TESS),"--version"],capture_output=True,timeout=10,check=True,env=env)
    req(b"5.4.0.20240606" in ver.stdout, "OCR binary version mismatch")
    torch.set_num_threads(2)
    model=efficientnet_b0(weights=None)
    model.classifier=torch.nn.Identity()
    model.load_state_dict(torch.load(ART/"frozen_backbone.pt",map_location="cpu",weights_only=True),strict=True)
    model.requires_grad_(False).eval()
    word=joblib.load(ART/"word_vectorizer.joblib")
    char=joblib.load(ART/"char_vectorizer.joblib")
    clf=joblib.load(ART/"fusion_classifier.joblib")
    req(clf.classes_.tolist()==[0,1] and clf.n_features_in_==51280,"Classifier schema mismatch")
    req(len(word.get_feature_names_out())==20000 and len(char.get_feature_names_out())==30000,"Vectorizer schema mismatch")
    canvas=Image.new("RGB",(384,384),(124,116,104))
    canvas.paste(contained,((384-contained.width)//2,(384-contained.height)//2))
    x=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])(canvas).unsqueeze(0)
    with torch.inference_mode():
        v=torch.nn.functional.normalize(model(x),p=2,dim=1).numpy().astype(np.float32)
    req(v.shape==(1,1280) and np.isfinite(v).all(),"Invalid visual features")
    o=subprocess.run([str(TESS),"stdin","stdout","-l","eng","--psm","11"],input=raw,capture_output=True,timeout=60,env=env)
    req(o.returncode==0,"OCR failed")
    req(len(o.stdout)<=1_000_000,"OCR output limit")
    text=o.stdout.decode("utf-8",errors="replace").strip().replace("\r\n","\n")
    t=normalize(hstack([word.transform([text]),char.transform([text])],format="csr"))
    f=hstack([csr_matrix(v)*math.sqrt(.75),t*math.sqrt(.25)],format="csr")
    req(f.shape==(1,51280),"Invalid fusion dimensions")
    p=clf.predict_proba(f)[0]
    req(p.shape==(2,) and np.isfinite(p).all() and np.isclose(p.sum(),1) and ((p>=0)&(p<=1)).all(),"Invalid probabilities")
    return {"status":"ok","phishing":float(p[0]),"legitimate":float(p[1]),
            "prediction":"phishing" if p[0]>=THRESHOLD else "legitimate",
            "ocr_status":"success" if text else "empty","ocr_text":text}

if __name__=="__main__":
    try:
        if sys.argv[1:]==["--probe"]:
            from PIL import Image,ImageDraw
            im=Image.new("RGB",(640,180),"white")
            ImageDraw.Draw(im).text((20,50),"Synthetic local integration check",fill="black")
            b=io.BytesIO(); im.save(b,format="PNG"); raw=b.getvalue()
        elif not sys.argv[1:]:
            raw=sys.stdin.buffer.read(MAX_BYTES+1)
        else:
            raise RuntimeError("Unexpected arguments")
        out=infer(raw)
        if sys.argv[1:]==["--probe"]:
            out.pop("ocr_text",None)
        print(json.dumps(out,ensure_ascii=True,allow_nan=False))
        sys.exit(0 if out["status"] in ("ok","invalid_image") else 2)
    except Exception as exc:
        # No OCR contents, image data or user-supplied URLs in logs.
        print(json.dumps({"status":"unavailable","reason":type(exc).__name__}))
        sys.exit(2)
