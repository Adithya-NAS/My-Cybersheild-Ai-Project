/**
 * Cyber Shield AI — Domain information panel.
 * Displays key/value pairs from the backend's domain_info block.
 */
import { type ReactNode } from 'react';

interface DomainInfoPanelProps {
  /** Optional domain info from backend (may be absent). */
  domain_info?: { domain: string; is_suspicious?: boolean; risk_score?: number; reasons?: string[]; whois?: Record<string, unknown>; dns?: Record<string, unknown>; [key: string]: unknown };
}

export function DomainInfoPanel({ domain_info }: DomainInfoPanelProps): ReactNode {
  if (!domain_info) return null;

  return (
    <div className="space-y-3 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-3">{'Domain info'}</h4>
      <div className="grid grid-cols-2 gap-3 text-sm text-text-secondary">
        <div>
          <span className="font-medium text-text">{'Domain'}:</span>
          <span className="ml-2 text-text capitalize">{domain_info.domain}</span>
        </div>
        {domain_info.is_suspicious !== undefined && (
          <div>
            <span className="font-medium text-text">{'Suspicious'}:</span>
            <span className="ml-2">{domain_info.is_suspicious ? 'Yes' : 'No'}</span>
          </div>
        )}
        {domain_info.risk_score !== undefined && (
          <div>
            <span className="font-medium text-text">{'Risk score'}:</span>
            <span className="ml-2 text-danger font-mono">{domain_info.risk_score}</span>
          </div>
        )}
        {domain_info.reasons && domain_info.reasons.length > 0 && (
          <div>
            <span className="font-medium text-text">{'Reasons'}:</span>
            <ul className="list-disc pl-3 space-y-1 max-w-xs text-text-secondary">
              {domain_info.reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </div>
        )}
        {domain_info.whois && Object.keys(domain_info.whois).length > 0 && (
          <div>
            <span className="font-medium text-text">{'WHOIS'}:</span>
            <div className="mono text-xs text-text-secondary break-all">
              {Object.entries(domain_info.whois).map(([k, v]) => `${k}: ${v}`).join(', ')}
            </div>
          </div>
        )}
        {domain_info.dns && Object.keys(domain_info.dns).length > 0 && (
          <div>
            <span className="font-medium text-text">{'DNS'}:</span>
            <div className="mono text-xs text-text-secondary break-all">
              {Object.entries(domain_info.dns).map(([k, v]) => `${k}: ${v}`).join(', ')}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}