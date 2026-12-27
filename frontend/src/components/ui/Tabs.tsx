/**
 * Tabs component with keyboard navigation and controlled/uncontrolled modes.
 */
import { createContext, useContext, useState, useRef, useEffect, type ReactNode, type KeyboardEvent } from 'react';

interface TabsContextValue {
  value: string;
  onValueChange: (value: string) => void;
  orientation?: 'horizontal' | 'vertical';
}

const TabsContext = createContext<TabsContextValue | null>(null);

function useTabsContext() {
  const context = useContext(TabsContext);
  if (!context) {
    throw new Error('Tabs components must be used within a Tabs root');
  }
  return context;
}

interface TabsProps {
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  orientation?: 'horizontal' | 'vertical';
  children: ReactNode;
  className?: string;
}

export function Tabs({
  value: controlledValue,
  defaultValue,
  onValueChange,
  orientation = 'horizontal',
  children,
  className = '',
}: TabsProps) {
  const [uncontrolledValue, setUncontrolledValue] = useState(defaultValue || '');
  const isControlled = controlledValue !== undefined;
  const value = isControlled ? controlledValue : uncontrolledValue;

  const handleValueChange = (newValue: string) => {
    if (!isControlled) {
      setUncontrolledValue(newValue);
    }
    onValueChange?.(newValue);
  };

  return (
    <TabsContext.Provider value={{ value, onValueChange: handleValueChange, orientation }}>
      <div data-orientation={orientation} className={className}>
        {children}
      </div>
    </TabsContext.Provider>
  );
}

interface TabsListProps {
  children: ReactNode;
  className?: string;
  'aria-label'?: string;
}

export function TabsList({ children, className = '', 'aria-label': ariaLabel }: TabsListProps) {
  const { orientation } = useTabsContext();

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`
        inline-flex items-center justify-center gap-1 p-1 bg-card border border-border rounded-lg
        ${orientation === 'vertical' ? 'flex-col w-fit' : 'flex-row'}
        ${className}
      `}
    >
      {children}
    </div>
  );
}

interface TabsTriggerProps {
  value: string;
  children: ReactNode;
  disabled?: boolean;
  className?: string;
}

export function TabsTrigger({ value, children, disabled = false, className = '' }: TabsTriggerProps) {
  const { value: currentValue, onValueChange, orientation } = useTabsContext();
  const isActive = currentValue === value;
  const ref = useRef<HTMLButtonElement>(null);

  const handleClick = () => {
    if (!disabled) {
      onValueChange(value);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;

    const triggers = Array.from(
      ref.current?.closest('[role="tablist"]')?.querySelectorAll<HTMLButtonElement>('[role="tab"]:not(:disabled)') || []
    );
    const currentIndex = triggers.indexOf(ref.current!);
    let nextIndex = currentIndex;

    if (orientation === 'horizontal') {
      if (e.key === 'ArrowRight') nextIndex = (currentIndex + 1) % triggers.length;
      else if (e.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + triggers.length) % triggers.length;
      else if (e.key === 'Home') nextIndex = 0;
      else if (e.key === 'End') nextIndex = triggers.length - 1;
    } else {
      if (e.key === 'ArrowDown') nextIndex = (currentIndex + 1) % triggers.length;
      else if (e.key === 'ArrowUp') nextIndex = (currentIndex - 1 + triggers.length) % triggers.length;
      else if (e.key === 'Home') nextIndex = 0;
      else if (e.key === 'End') nextIndex = triggers.length - 1;
    }

    if (nextIndex !== currentIndex) {
      e.preventDefault();
      triggers[nextIndex]?.focus();
      onValueChange(triggers[nextIndex].getAttribute('data-value') || '');
    }
  };

  return (
    <button
      ref={ref}
      role="tab"
      aria-selected={isActive}
      aria-disabled={disabled}
      data-state={isActive ? 'active' : 'inactive'}
      data-value={value}
      data-orientation={orientation}
      onClick={handleClick}
      onKeyDown={handleKeyDown}
      disabled={disabled}
      type="button"
      className={`
        flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium rounded-md transition-all duration-200
        focus:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-background
        disabled:opacity-50 disabled:pointer-events-none
        ${isActive
          ? 'bg-background text-text shadow-sm'
          : 'text-text-secondary hover:text-text hover:bg-border'}
        ${className}
      `}
    >
      {children}
    </button>
  );
}

interface TabsContentProps {
  value: string;
  children: ReactNode;
  className?: string;
  forceMount?: boolean;
}

export function TabsContent({ value, children, className = '', forceMount = false }: TabsContentProps) {
  const { value: currentValue } = useTabsContext();
  const isActive = currentValue === value;
  const ref = useRef<HTMLDivElement>(null);
  const [isMounted, setIsMounted] = useState(isActive || forceMount);

  useEffect(() => {
    if (isActive) setIsMounted(true);
  }, [isActive]);

  if (!isMounted && !forceMount) return null;

  return (
    <div
      ref={ref}
      role="tabpanel"
      aria-labelledby={`tab-${value}`}
      data-state={isActive ? 'active' : 'inactive'}
      data-value={value}
      className={`
        ${isActive ? 'animate-fade-in' : 'hidden'}
        ${className}
      `}
      tabIndex={0}
    >
      {children}
    </div>
  );
}