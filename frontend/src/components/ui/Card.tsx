/**
 * Cyber Shield AI — Card primitive.
 * Variants: default (--color-card), secondary (--color-card-secondary).
 */
import { type ReactNode } from 'react';

interface CardProps {
  children: ReactNode;
  variant?: 'default' | 'secondary';
  className?: string;
  onClick?: () => void;
  hoverable?: boolean;
}

export function Card({
  children,
  variant = 'default',
  className = '',
  onClick,
  hoverable = false,
}: CardProps) {
  const base = `bg-card rounded-xl border border-border transition-all duration-200 ${
    variant === 'secondary' ? 'bg-card-secondary' : ''
  } ${hoverable ? 'hover:shadow-card-hover cursor-pointer' : ''} ${className}`;
  return onClick ? (
    <div className={base} onClick={onClick} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && onClick()}>
      {children}
    </div>
  ) : (
    <div className={base}>{children}</div>
  );
}