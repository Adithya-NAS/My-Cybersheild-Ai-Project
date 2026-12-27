// Cyber Shield AI: offline translations of reviewed security guidance.
// Display only: never modify the backend response or risk values.
type Translate = (key: string) => string;
const EXACT: Readonly<Record<string, string>> = {
  "No immediate threats detected. Continue normal use.": "safety.localized.01",
  "Stay cautious with unexpected links or attachments from unknown sources.": "safety.localized.02",
  "Do not click links or download attachments from this source.": "safety.localized.03",
  "Verify the sender through a separate trusted channel before acting.": "safety.localized.04",
  "Consider reporting the message if it arrived unsolicited.": "safety.localized.05",
  "Do not interact with this content. Avoid clicking links or downloading files.": "safety.localized.06",
  "Delete the message and block the sender if possible.": "safety.localized.07",
  "Report it to your IT/security team and run a device security scan.": "safety.localized.08",
  "No immediate threats detected in this text. Continue normal use.": "safety.localized.09",
  "No immediate threats detected for this URL. Continue normal browsing.": "safety.localized.10",
  "Stay cautious with unexpected links from unknown sources.": "safety.localized.11",
  "No immediate threats detected in this image. Continue normal use.": "safety.localized.12",
  "Stay cautious with images or attachments from unknown sources.": "safety.localized.13",
  "No immediate threats detected in this QR code. Continue normal use.": "safety.localized.14",
  "Stay cautious when scanning QR codes from unknown sources.": "safety.localized.15",
  "Do not visit this URL or enter any credentials.": "safety.localized.16",
  "Verify the domain through a separate trusted channel before visiting.": "safety.localized.17",
  "Consider reporting the link if it arrived unsolicited.": "safety.localized.18",
  "Do not download or share this image further.": "safety.localized.19",
  "Verify the source through a separate trusted channel before acting.": "safety.localized.20",
  "Consider reporting the image if it arrived unsolicited.": "safety.localized.21",
  "Do not visit the decoded link or enter any credentials.": "safety.localized.22",
  "Verify the source through a separate trusted channel before scanning again.": "safety.localized.23",
  "Consider reporting the QR code if it arrived unsolicited.": "safety.localized.24",
  "Do not visit this URL. Avoid entering any credentials or personal data.": "safety.localized.25",
  "Close the page and block the domain if possible.": "safety.localized.26",
  "Do not interact with this content. Avoid downloading or sharing files.": "safety.localized.27",
  "Delete the image and block the sender if possible.": "safety.localized.28",
  "Do not interact with this content. Avoid visiting the decoded link.": "safety.localized.29",
  "Do not treat a legitimate model prediction as proof of safety.": "safety.localized.30",
  "Verify unexpected requests through official channels; scan any URL or text separately.": "safety.localized.31",
  "Never provide passwords or payment details solely on the basis of an image scan.": "safety.localized.32",
  "Raw OCR text and URLs are not stored in image scan history or returned by this endpoint.": "safety.localized.33",
  "Do not click any links in this message": "safety.localized.34",
  "Do not provide any personal or financial information": "safety.localized.35",
  "Report to cybercrime.gov.in or call 1930": "safety.localized.36",
  "Block and delete the message": "safety.localized.37",
  "Links in this message may be unsafe. Verify the destination independently.": "safety.localized.38",
  "Exercise caution - this message has suspicious characteristics": "safety.localized.39",
  "Verify independently through official channels": "safety.localized.40",
  "Do not click links without verifying the destination": "safety.localized.41",
  "Report if you believe this is a scam": "safety.localized.42",
  "This message appears safe based on current analysis": "safety.localized.43",
  "Always verify unexpected requests through official channels": "safety.localized.44",
  "Stay vigilant for future messages": "safety.localized.45",
  "Experimental AI: quality gate not met. Results do not guarantee safety. Verify independently.": "safety.localized.46",
  "Security Analysis Results": "safety.localized.47",
  "AI prediction, confidence, risk score and safety precautions.": "safety.localized.48",
  "Ready for security analysis. Click Analyze QR to continue.": "safety.localized.49",
  "Security analysis failed:": "safety.localized.50",
  "Security analysis completed successfully.": "safety.localized.51",
  "Security analysis in progress...": "safety.localized.52",
  "Verified image analysis unavailable. No safe verdict can be issued.": "safety.localized.53",
  "College demonstration candidate. Quality gate failed; Zenodo phishing recall 29.11%. A legitimate prediction does not establish safety.": "safety.localized.54",
  "Local text model provided additional evidence.": "safety.localized.55",
  "Optional text analysis unavailable.": "safety.localized.56",
  "Optional local URL analysis incomplete; completed URLs retained.": "safety.localized.57",
  "OCR returned no text. Visual evidence alone does not establish safety.": "safety.localized.58",
  "Frozen image model or OCR unavailable. Safety not verified; retry later.": "safety.localized.59",
  "SSL certificate is invalid or missing": "safety.localized.60",
  "Unsafe QR payload scheme blocked": "safety.localized.61",
  "QR model classification": "safety.localized.62",
  "Empty image file.": "safety.localized.71",
  "QR data exceeds 5000 character limit": "safety.localized.72",
  "No QR code detected yet": "safety.localized.73",
  "Camera permission denied. Please allow camera access in browser settings.": "safety.localized.74",
  "No camera found on this device.": "safety.localized.75",
  "Camera is already in use by another application.": "safety.localized.76",
  "Camera requires HTTPS or localhost.": "safety.localized.77"
};
const TEMPLATES: ReadonlyArray<readonly [RegExp, string]> = [
  [new RegExp("^Verify\\ UPI\\ recipient\\ details\\ in\\ QR\\ \\#(.+?)\\ before\\ making\\ payment$"), "safety.localized.63"],
  [new RegExp("^Check\\ if\\ you\\ initiated\\ the\\ payment\\ request\\ in\\ QR\\ \\#(.+?)$"), "safety.localized.64"],
  [new RegExp("^URL\\ flagged\\ by\\ (.+?):\\ (.+?)$"), "safety.localized.65"],
  [new RegExp("^Domain\\ is\\ very\\ new\\ \\((.+?)\\ days\\ old\\)$"), "safety.localized.66"],
  [new RegExp("^QR\\ code\\ \\#(.+?)\\ contains\\ UPI\\ payment\\ request$"), "safety.localized.67"],
  [new RegExp("^High\\ value\\ UPI\\ request\\ in\\ QR\\ \\#(.+?):\\ \u20b9(.+?)$"), "safety.localized.68"],
  [new RegExp("^Unsafe\\ URL\\ scheme\\ blocked:\\ (.+?)$"), "safety.localized.69"],
  [new RegExp("^QR\\ \\#(.+?)\\ destination\\ flagged\\ by\\ (.+?)$"), "safety.localized.70"],
  [new RegExp("^Camera\\ startup\\ failed:\\ (.+?)$"), "safety.localized.78"],
];
const INDICATOR_KEYS: Readonly<Record<string, string>> = {
  "threat_intel": "safety.indicator.threat_intel",
  "domain_age": "safety.indicator.domain_age",
  "ssl_invalid": "safety.indicator.ssl_invalid",
  "unsafe_scheme": "safety.indicator.unsafe_scheme",
  "upi_payment": "safety.indicator.upi_payment",
  "high_value_upi": "safety.indicator.high_value_upi",
  "qr_model": "safety.indicator.qr_model",
  "qr_model_classification": "safety.indicator.qr_model_classification",
  "qr_payload": "safety.indicator.qr_payload",
  "image_demo_limitations": "safety.indicator.image_demo_limitations",
  "image_fusion_candidate": "safety.indicator.image_fusion_candidate",
  "image_supporting_text": "safety.indicator.image_supporting_text",
  "image_supporting_text_unavailable": "safety.indicator.image_supporting_text_unavailable",
  "image_supporting_url_unavailable": "safety.indicator.image_supporting_url_unavailable",
  "image_ocr_empty": "safety.indicator.image_ocr_empty",
  "image_fusion_unavailable": "safety.indicator.image_fusion_unavailable",
  "image_risk_breakdown": "safety.indicator.image_risk_breakdown",
  "text_url_risk_breakdown": "safety.indicator.text_url_risk_breakdown"
};

export function localizeSafetyMessage(message: string, t: Translate, annotateUnknown = true): string {
  const text = message.trim();
  const key = Object.prototype.hasOwnProperty.call(EXACT, text) ? EXACT[text] : undefined;
  if (key) return t(key);
  for (const [pattern, templateKey] of TEMPLATES) {
    const match = pattern.exec(text);
    if (match) return t(templateKey).replace(/\{([0-9]+)\}/g, (token, index: string) =>
      match[Number(index)] ?? token);
  }
  // Do not guess, remove or misrepresent an unrecognized backend warning.
  // Keep the original evidence, marked clearly in the selected language.
  if (!annotateUnknown) return message;
  const prefix = t('safety.untranslatedPrefix');
  return prefix === 'Original message (translation unavailable):' ? message : prefix + ' ' + message;
}

export function localizeSafetyIndicator(type: string, t: Translate): string {
  const key = Object.prototype.hasOwnProperty.call(INDICATOR_KEYS, type) ? INDICATOR_KEYS[type] : undefined;
  return key ? t(key) : type.replace(/_/g, ' ');
}
