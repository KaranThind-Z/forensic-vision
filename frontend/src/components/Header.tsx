import React from 'react';
import { ShieldCheck, Cpu } from 'lucide-react';
import { HealthResponse } from '../types/analysis';

interface HeaderProps {
  health: HealthResponse | null;
  healthError: string | null;
}

export const Header: React.FC<HeaderProps> = ({ health, healthError }) => {
  const [fetchedHealth, setFetchedHealth] = React.useState<HealthResponse | null>(null);

  React.useEffect(() => {
    if (!health) {
      fetch('/api/health')
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setFetchedHealth(data);
        })
        .catch(() => {});
    }
  }, [health]);

  const activeHealth = health || fetchedHealth;
  const isOnline = !!activeHealth && !healthError;
  const healthStatus = activeHealth?.status?.toLowerCase() || 'offline';

  const getStatusColor = () => {
    if (!isOnline || healthStatus === 'unhealthy' || healthStatus === 'offline') return 'var(--rose)';
    if (healthStatus === 'degraded') return 'var(--amber)';
    return 'var(--emerald)';
  };

  const getStatusLabel = () => {
    const rawVersion = (activeHealth?.version || '3.0.0').replace(/^v/, '');
    const versionLabel = `v${rawVersion}`;
    if (!isOnline) return 'BACKEND DISCONNECTED';
    if (healthStatus === 'degraded') return `SYSTEM DEGRADED (${versionLabel})`;
    if (healthStatus === 'unhealthy') return `SYSTEM UNHEALTHY (${versionLabel})`;
    return `SYSTEM HEALTHY (${versionLabel})`;
  };

  return (
    <header className="header">
      <div className="brand-wrapper">
        <div className="brand-icon">
          <ShieldCheck size={26} />
        </div>
        <div className="brand-text">
          <h1>DEEPSHIELD AI</h1>
          <p>Explainable AI-Powered Image & Video Authenticity Analysis</p>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <div className="status-badge" style={{ borderColor: getStatusColor() }}>
          <span
            className={`status-dot`}
            style={{
              backgroundColor: getStatusColor(),
              boxShadow: `0 0 8px ${getStatusColor()}`
            }}
          />
          <span className="mono" style={{ fontSize: '0.8rem', color: getStatusColor() }}>
            {getStatusLabel()}
          </span>
        </div>
        {health?.models_status && (
          <div className="status-badge" style={{ color: 'var(--text-muted)' }}>
            <Cpu size={14} style={{ color: 'var(--cyan-primary)' }} />
            <span className="mono" style={{ fontSize: '0.75rem' }}>
              Models: {Object.keys(health.models_status).filter(k => health.models_status[k]?.available).join(' | ').toUpperCase() || 'Validation Only'}
            </span>
          </div>
        )}
      </div>
    </header>
  );
};
