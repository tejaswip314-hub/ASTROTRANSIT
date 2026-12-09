import React from 'react';
import { Telescope, Orbit, Activity, Database, Cpu, Search, Circle } from 'lucide-react';
import { BackendHealth, BackendReadiness } from '../../types';

export type NavTab = 'overview' | 'explorer' | 'transit' | 'simulator' | 'ml' | 'provenance';

type ReadinessState =
  | BackendReadiness
  | { status: 'offline'; pipeline_available: false; model_loadable: false; notes: string[] };

interface Props {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: BackendHealth;
  readiness?: ReadinessState;
}

export const Navbar: React.FC<Props> = ({ activeTab, onSelectTab, health, readiness }) => {
  const navItems: { id: NavTab; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Dashboard', icon: <Telescope className="w-4 h-4" /> },
    { id: 'explorer', label: 'Candidate Explorer', icon: <Search className="w-4 h-4" /> },
    { id: 'transit', label: 'Transit Analysis', icon: <Activity className="w-4 h-4" /> },
    { id: 'simulator', label: '3D Simulator', icon: <Orbit className="w-4 h-4 text-cyan-400" /> },
    { id: 'ml', label: 'Machine Learning', icon: <Cpu className="w-4 h-4" /> },
    { id: 'provenance', label: 'Data Provenance', icon: <Database className="w-4 h-4" /> },
  ];

  const getStatusColor = () => {
    if (health.status === 'ok') return 'text-emerald-400 border-emerald-800 bg-emerald-950/60';
    if (health.status === 'degraded') return 'text-amber-400 border-amber-800 bg-amber-950/60';
    return 'text-slate-400 border-slate-700 bg-slate-900/60';
  };

  const getStatusLabel = () => {
    if (health.status === 'ok') return 'API CONNECTED';
    if (health.status === 'degraded') return 'API DEGRADED';
    return 'BACKEND OFFLINE';
  };

  // Phase 21: pill reflects ONLY the serving (Phase 5) model's verified
  // facts from the unified contract. The Phase 19A training experiment is
  // never described as the serving model here.
  const serving =
    (readiness && readiness.status !== 'offline'
      ? readiness.model_status?.serving_model
      : undefined) ?? health.model_status?.serving_model;
  const modelLabel = !readiness || readiness.status === 'offline' || health.status === 'offline'
    ? 'SERVING MODEL: BACKEND OFFLINE'
    : serving
      ? serving.loaded
        ? 'SERVING MODEL LOADED (EXPERIMENTAL)'
        : serving.checkpoint_present && serving.checkpoint_verified
          ? 'SERVING VERIFIED — NOT LOADED (EXP.)'
          : serving.load_state === 'load_failed'
            ? 'SERVING MODEL: LOAD FAILED'
            : serving.checkpoint_present
              ? 'SERVING MODEL: HASH MISMATCH'
              : 'SERVING MODEL: NO CHECKPOINT'
      : 'SERVING MODEL: NOT CHECKED';
  const modelColor = serving?.loaded && readiness?.status !== 'offline'
    ? 'text-cyan-300 border-cyan-800 bg-cyan-950/40'
    : serving?.checkpoint_present && serving?.checkpoint_verified && readiness?.status !== 'offline'
      ? 'text-cyan-300 border-cyan-800 bg-cyan-950/40'
      : readiness && readiness.status !== 'offline' && health.status !== 'offline'
        ? 'text-amber-300 border-amber-800 bg-amber-950/40'
        : 'text-slate-400 border-slate-700 bg-slate-900/60';

  return (
    <header className="sticky top-0 z-50 bg-space-950/90 border-b border-slate-800 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between gap-3 min-h-16 py-2 flex-wrap sm:flex-nowrap">
          {/* Logo & Brand */}
          <div
            onClick={() => onSelectTab('overview')}
            className="flex items-center gap-3 cursor-pointer group select-none min-w-0"
          >
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-glow-cyan shrink-0">
              <Telescope className="w-5 h-5 text-space-950 font-bold" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold tracking-wider text-white">ASTROTRANSIT</span>
                <span className="px-1.5 py-0.2 text-[10px] font-mono rounded bg-cyan-950 text-cyan-400 border border-cyan-800">
                  v1.0
                </span>
              </div>
              <p className="text-[10px] font-mono text-slate-400 tracking-tight leading-tight">
                NASA Kepler Exoplanet Transit Analysis
              </p>
            </div>
          </div>

          {/* Nav Links */}
          <nav className="hidden lg:flex items-center gap-1 font-mono text-xs">
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => onSelectTab(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg transition-all ${
                    isActive
                      ? 'bg-space-850 text-cyan-300 font-semibold border border-cyan-800/60 shadow-glow-cyan'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-space-900'
                  }`}
                >
                  {item.icon}
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Backend Status indicator */}
          <div className="flex items-center gap-2 shrink-0 sm:ml-auto lg:ml-0 flex-wrap justify-end">
            <div
              className={`flex items-center gap-2 px-2.5 py-1 rounded-full border text-[11px] font-mono ${getStatusColor()}`}
              title="FastAPI backend health"
            >
              <Circle className="w-2 h-2 fill-current animate-pulse" />
              <span className="whitespace-nowrap">{getStatusLabel()}</span>
            </div>
            <div
              className={`hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-full border text-[11px] font-mono ${modelColor}`}
              title="Phase 5 serving model state from the unified model-status contract (experimental; ASTROTRANSIT-domain validation pending — load state does not imply validation)"
            >
              <Cpu className="w-3 h-3" />
              <span className="whitespace-nowrap">{modelLabel}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Tablet/mobile nav row */}
      <div className="lg:hidden flex overflow-x-auto py-2 px-4 gap-1.5 border-t border-slate-800/60 bg-space-900/70 font-mono text-xs scrollbar-thin">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => onSelectTab(item.id)}
            aria-current={activeTab === item.id ? 'page' : undefined}
            className={`flex items-center gap-1.5 px-3 py-2 rounded-lg whitespace-nowrap transition-colors ${
              activeTab === item.id
                ? 'bg-cyan-950/80 text-cyan-300 border border-cyan-800/80'
                : 'text-slate-400 hover:text-slate-200 hover:bg-space-850'
            }`}
          >
            {item.icon}
            {item.label}
          </button>
        ))}
      </div>
    </header>
  );
};
