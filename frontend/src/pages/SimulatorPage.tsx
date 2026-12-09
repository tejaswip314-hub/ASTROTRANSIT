import React, { useState } from 'react';
import { Transit3DSimulator } from '../components/simulator/Transit3DSimulator';
import { SIMULATOR_PRESETS, SimulatorPreset, PARAMETER_DOCS } from '../data/astroData';
import { Orbit, Compass, BookOpen, Layers, Info, ShieldCheck, Activity, AlertCircle, ChevronDown, ChevronUp, Database } from 'lucide-react';

export const SimulatorPage: React.FC = () => {
  const [selectedPreset, setSelectedPreset] = useState<SimulatorPreset>(SIMULATOR_PRESETS[0]);
  const [activeTab, setActiveTab] = useState<'illustrative_presets' | 'astrotransit_detections'>('illustrative_presets');
  const [expandedParam, setExpandedParam] = useState<string | null>(null);

  const toggleParam = (key: string) => {
    setExpandedParam(expandedParam === key ? null : key);
  };

  return (
    <div className="space-y-8">
      {/* Simulator Navigation Banner */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <Orbit className="w-6 h-6 text-cyan-400" />
              <h1 className="text-2xl font-bold text-white tracking-tight">3D Exoplanet Transit Laboratory</h1>
            </div>
            <p className="text-xs text-slate-400 font-mono mt-1">
              Interactive 3D Keplerian Mechanics &bull; Real-Time Synchronized Geometric Occultation &bull; Guided Explanation
            </p>
          </div>

          {/* Section Selector: Presets vs ASTROTRANSIT BLS Detections */}
          <div className="flex items-center gap-2 bg-space-950 p-1.5 rounded-xl border border-slate-800 font-mono text-xs">
            <button
              onClick={() => setActiveTab('illustrative_presets')}
              className={`px-3.5 py-2 rounded-lg transition-all font-bold ${
                activeTab === 'illustrative_presets'
                  ? 'bg-cyan-600 text-white shadow-glow-cyan'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Illustrative System Presets
            </button>
            <button
              onClick={() => setActiveTab('astrotransit_detections')}
              className={`px-3.5 py-2 rounded-lg transition-all font-bold flex items-center gap-1.5 ${
                activeTab === 'astrotransit_detections'
                  ? 'bg-cyan-600 text-white shadow-glow-cyan'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <Activity className="w-3.5 h-3.5 text-cyan-400" />
              ASTROTRANSIT BLS Detections
            </button>
          </div>
        </div>

        {/* Tab 1: Illustrative Presets List */}
        {activeTab === 'illustrative_presets' && (
          <div className="mt-5 pt-4 border-t border-slate-800/80">
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span className="text-slate-400 mr-1 text-[11px] uppercase tracking-wider font-bold">SELECT PRESET SYSTEM:</span>
              {SIMULATOR_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  onClick={() => setSelectedPreset(preset)}
                  className={`px-3.5 py-2 rounded-xl border transition-all ${
                    selectedPreset.id === preset.id
                      ? 'bg-cyan-950 text-cyan-300 border-cyan-500 font-bold shadow-glow-cyan'
                      : 'bg-space-950 text-slate-400 border-slate-800 hover:text-slate-200 hover:bg-space-850'
                  }`}
                >
                  {preset.name}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* View Content depending on active tab */}
      {activeTab === 'illustrative_presets' ? (
        <>
          {/* Main 3D Simulator Component */}
          <Transit3DSimulator
            key={selectedPreset.id}
            preset={selectedPreset}
          />

          {/* Scientific Parameters Educational Section */}
          <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-6">
            <div className="flex items-center justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <BookOpen className="w-5 h-5 text-cyan-400" />
                <h3 className="text-base font-bold text-white">Scientific Parameters & Orbital Mechanics Guide</h3>
              </div>
              <span className="text-xs font-mono text-slate-400">Click any parameter for rigorous mathematical definitions</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 font-mono text-xs">
              {Object.entries(PARAMETER_DOCS).map(([key, doc]) => {
                const isExpanded = expandedParam === key;
                return (
                  <div
                    key={key}
                    className="bg-space-950 border border-slate-800 hover:border-slate-700 rounded-xl p-4 transition-colors flex flex-col justify-between"
                  >
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <div className="font-bold text-slate-100 flex items-center gap-1.5">
                          <span className="text-cyan-400 font-extrabold">{doc.symbol}</span> &bull; {doc.name}
                        </div>
                        <button
                          onClick={() => toggleParam(key)}
                          className="p-1 rounded bg-space-850 text-slate-400 hover:text-white"
                          title="Toggle Rigorous Explanation"
                        >
                          {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                        </button>
                      </div>

                      <p className="text-slate-300 font-sans leading-relaxed text-[11px] mb-2">
                        {doc.simpleDescription}
                      </p>
                    </div>

                    {/* Expandable Mathematical Rigor */}
                    {isExpanded ? (
                      <div className="mt-3 pt-3 border-t border-slate-800/80 space-y-2 text-[11px]">
                        <div className="p-2 rounded bg-space-900 border border-cyan-900/50 text-cyan-300 font-mono text-center">
                          {doc.formula}
                        </div>
                        <p className="text-slate-400 font-sans leading-relaxed">
                          {doc.rigorousDefinition}
                        </p>
                        <div className="text-[10px] text-amber-400/90 pt-1">
                          <strong>Physical Note:</strong> {doc.physicalNote}
                        </div>
                      </div>
                    ) : (
                      <button
                        onClick={() => toggleParam(key)}
                        className="text-[10px] text-cyan-400 hover:text-cyan-300 font-bold self-start mt-2"
                      >
                        + View Formula &amp; Scientific Definition
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Model Simplifications vs Reality Disclaimer */}
            <div className="p-4 bg-space-950 rounded-xl border border-slate-800 text-xs font-mono text-slate-400 flex items-start gap-3">
              <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
              <div>
                <strong className="text-slate-200">Simplified Geometric Calculation vs. Realistic Physical Model:</strong>
                <p className="font-sans text-[11px] mt-1 leading-relaxed text-slate-400">
                  The real-time simulator uses an analytical geometric cross-section calculation with quadratic limb darkening.
                  In genuine astrophysical research (e.g. Mandel &amp; Agol 2002), models also account for stellar oblation,
                  differential rotation, starspot crossings, planetary tidal distortions, gravitational microlensing, and instrument systematic noise.
                </p>
              </div>
            </div>
          </div>
        </>
      ) : (
        /* Tab 2: Dedicated ASTROTRANSIT BLS Detections Section */
        <div className="bg-space-900 border border-slate-800 rounded-2xl p-8 shadow-xl space-y-6 font-mono text-xs">
          <div className="flex items-center gap-3 pb-4 border-b border-slate-800">
            <div className="p-3 rounded-xl bg-cyan-950 border border-cyan-800 text-cyan-400">
              <Activity className="w-6 h-6" />
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-cyan-400 font-bold">
                ASTROTRANSIT PIPELINE DISCOVERY SECTION
              </div>
              <h2 className="text-lg font-bold text-white">Genuine ASTROTRANSIT BLS Search Results</h2>
            </div>
          </div>

          {/* Honest Scientific Status Banner */}
          <div className="bg-space-950 border border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center gap-2 text-amber-400 font-bold text-sm">
              <AlertCircle className="w-4 h-4" />
              <span>Pipeline In Progress &bull; No Finalized Detection Candidates Available Yet</span>
            </div>

            <p className="text-slate-300 font-sans leading-relaxed text-xs">
              This section is strictly reserved for genuine candidates discovered by the ASTROTRANSIT Box Least Squares (BLS)
              search pipeline. In accordance with <strong>AGENTS.md §3 (Scientific Integrity)</strong>, we never fabricate host-star associations,
              planet names, or fake discovery ephemerides.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t border-slate-800 text-slate-400 text-xs">
              <div>
                Pilot Target Count: <strong className="text-white">30 KEPIDs</strong>
              </div>
              <div>
                Verified FITS Input Products: <strong className="text-cyan-400">471 Products</strong>
              </div>
              <div>
                Status: <strong className="text-amber-400">Processing in background (progress.json active)</strong>
              </div>
            </div>
          </div>

          <div className="p-4 bg-cyan-950/20 border border-cyan-900/50 rounded-xl text-slate-300 text-xs flex items-start gap-3">
            <ShieldCheck className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-white mb-1">Independent Discovery Rule:</div>
              <p className="font-sans leading-relaxed text-slate-400 text-[11px]">
                Once OpenCode's pipeline completes execution of <code className="text-cyan-400 font-mono">scripts/pilot_workflow.py process-local</code>,
                the resulting detected candidates from <code className="text-cyan-400 font-mono">data/processed/pilot/pilot_30_official_20261129T012221Z/</code> will
                automatically populate this section with real BLS period, epoch, transit depth, and SNR.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
