import { Component, ErrorInfo, ReactNode } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface Props {
  children: ReactNode;
  fallback?: ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      error,
    };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo): void {
    console.error('[ErrorBoundary] Uncaught React error:', error, errorInfo);
  }

  private handleReload = (): void => {
    window.location.reload();
  };

  private handleReset = (): void => {
    this.setState({ hasError: false, error: null });
  };

  public render(): ReactNode {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback;
      }

      return (
        <div
          style={{
            minHeight: '100vh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '24px',
            background: 'var(--bg-primary, #f7f9fc)',
            color: 'var(--text-main, #0f172a)',
            fontFamily: 'Inter, system-ui, -apple-system, sans-serif',
          }}
        >
          <div
            className="glass-card"
            style={{
              maxWidth: '540px',
              width: '100%',
              padding: '32px',
              textAlign: 'center',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '20px',
              border: '1px solid rgba(220, 38, 38, 0.25)',
              boxShadow: 'var(--shadow-lg, 0 10px 25px rgba(15, 23, 42, 0.08))',
            }}
          >
            <div
              style={{
                width: '64px',
                height: '64px',
                borderRadius: '50%',
                background: 'rgba(220, 38, 38, 0.12)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--rose, #dc2626)',
              }}
            >
              <AlertTriangle size={36} />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <h2 style={{ fontSize: '1.4rem', fontWeight: 800, margin: 0 }}>
                Something went wrong.
              </h2>
              <p style={{ color: 'var(--text-muted, #475569)', fontSize: '0.95rem', margin: 0, lineHeight: 1.5 }}>
                Something went wrong. Please try a different image.
              </p>
              {this.state.error && (
                <div
                  className="mono"
                  style={{
                    marginTop: '8px',
                    padding: '8px 12px',
                    background: 'var(--bg-tertiary, #f1f5f9)',
                    borderRadius: '6px',
                    fontSize: '0.75rem',
                    color: 'var(--rose, #dc2626)',
                    textAlign: 'left',
                    wordBreak: 'break-word',
                  }}
                >
                  {this.state.error.message}
                </div>
              )}
            </div>

            <div style={{ display: 'flex', gap: '12px', width: '100%', justifyContent: 'center' }}>
              <button
                className="btn-primary"
                onClick={this.handleReload}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '8px',
                  justifyContent: 'center',
                  padding: '10px 24px',
                  fontSize: '0.9rem',
                }}
              >
                <RefreshCw size={16} />
                <span>Reload</span>
              </button>
              <button
                className="btn-secondary"
                onClick={this.handleReset}
                style={{
                  padding: '10px 20px',
                  fontSize: '0.9rem',
                }}
              >
                Try Again
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
