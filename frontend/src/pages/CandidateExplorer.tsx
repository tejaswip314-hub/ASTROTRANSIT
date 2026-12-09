import React, { useEffect, useMemo, useState } from 'react';
import { Search, Activity, X, ShieldCheck, AlertTriangle } from 'lucide-react';
import { apiClient, CandidatesResult } from '../api/client';
import { Candidate } from '../types';

interface Props {
  onSelectCandidateForAnalysis: (candidate: Candidate) => void;
}

export const CandidateExplorer: React.FC<Props> = ({ onSelectCandidateForAnalysis }) => {
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadState, setLoadState] = useState<CandidatesResult['status']>('empty');
  const [loadMessage, setLoadMessage] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedDisposition, setSelectedDisposition] = useState<string>('ALL');
  const [minDepthPpm, setMinDepthPpm] = useState<number>(0);
  const [inspectedCandidate, setInspectedCandidate] = useState<Candidate | null>(null);

  useEffect(() => {
    let mounted = true;
    async function load() {
      setLoading(true);
      const result = await apiClient.getCandidates();
      if (mounted) {
        setCandidates(result.candidates);
        setLoadState(result.status);
        setLoadMessage('message' in result ? result.message : '');
        setLoading(false);
      }
    }
    load();
    return () => {
      mounted = false;
    };
  }, []);

  // Filter candidates
  const filteredCandidates = useMemo(() => {
    return candidates.filter((c) => {
      // Search
      const query = searchQuery.toLowerCase().trim();
      const matchesSearch =
        !query ||
        c.kepid.toString().includes(query) ||
        c.koi_name.toLowerCase().includes(query) ||
        (c.kepler_name && c.kepler_name.toLowerCase().includes(query));

      // Disposition filter
      const matchesDisp =
        selectedDisposition === 'ALL' ||
        (selectedDisposition === 'CANDIDATE' && c.koi_pdisposition === 'CANDIDATE') ||
        (selectedDisposition === 'FALSE POSITIVE' && c.koi_pdisposition === 'FALSE POSITIVE') ||
        (selectedDisposition === 'CONFIRMED' && c.koi_disposition === 'CONFIRMED');

      // Depth filter
      const matchesDepth = c.depth_ppm >= minDepthPpm;

      return matchesSearch && matchesDisp && matchesDepth;
    });
  }, [candidates, searchQuery, selectedDisposition, minDepthPpm]);

  return (
    <div className="space-y-6">
      {/* Top Filter and Search Bar */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-5 pb-4 border-b border-slate-800">
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Kepler Candidate Explorer</h2>
            <p className="text-xs text-slate-400 font-mono mt-0.5">
              Verified BLS discovery candidates only (no catalogue demo rows shown as pipeline discoveries).
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
            <span>
              Showing <strong className="text-cyan-400">{filteredCandidates.length}</strong> of {candidates.length} targets
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Search box */}
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              placeholder="Search KEPID, KOI, or Kepler name..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full bg-space-950 border border-slate-800 rounded-xl pl-10 pr-4 py-2 text-xs font-mono text-slate-100 placeholder-slate-500 focus:outline-none focus:border-cyan-500 transition-colors"
            />
          </div>

          {/* Disposition Filter */}
          <div className="flex items-center gap-2">
            <span className="text-xs font-mono text-slate-400 shrink-0">Disposition:</span>
            <select
              value={selectedDisposition}
              onChange={(e) => setSelectedDisposition(e.target.value)}
              className="w-full bg-space-950 border border-slate-800 rounded-xl px-3 py-2 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              <option value="ALL">All Dispositions</option>
              <option value="CANDIDATE">Candidate-like (koi_pdisposition)</option>
              <option value="FALSE POSITIVE">False Positive (koi_pdisposition)</option>
              <option value="CONFIRMED">Confirmed Exoplanets</option>
            </select>
          </div>

          {/* Depth Slider */}
          <div className="flex items-center gap-3">
            <span className="text-xs font-mono text-slate-400 shrink-0">Min Depth:</span>
            <input
              type="range"
              min="0"
              max="15000"
              step="200"
              value={minDepthPpm}
              onChange={(e) => setMinDepthPpm(parseFloat(e.target.value))}
              className="w-full accent-cyan-500 bg-space-950 h-1.5 rounded cursor-pointer"
            />
            <span className="text-xs font-mono text-cyan-400 w-16 text-right">{minDepthPpm} ppm</span>
          </div>
        </div>
      </div>

      {/* Candidate Table */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead className="bg-space-950/80 text-slate-400 border-b border-slate-800 select-none">
              <tr>
                <th className="py-3 px-4">KEPID / KOI</th>
                <th className="py-3 px-4">Disposition</th>
                <th className="py-3 px-4">Period (days)</th>
                <th className="py-3 px-4">Epoch (BKJD)</th>
                <th className="py-3 px-4">Duration (h)</th>
                <th className="py-3 px-4">Depth (ppm)</th>
                <th className="py-3 px-4">Rp (R⊕)</th>
                <th className="py-3 px-4">S/N</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {loading && (
                <tr>
                  <td colSpan={9} className="py-10 px-4 text-center text-slate-400">
                    Loading verified candidate artifacts...
                  </td>
                </tr>
              )}
              {!loading && loadState === 'error' && (
                <tr>
                  <td colSpan={9} className="py-10 px-4 text-center text-rose-300">
                    <div className="inline-flex items-center gap-2"><AlertTriangle className="w-4 h-4" />{loadMessage}</div>
                  </td>
                </tr>
              )}
              {!loading && loadState === 'unavailable' && (
                <tr>
                  <td colSpan={9} className="py-10 px-4 text-center text-amber-300">
                    <div className="inline-flex items-center gap-2"><AlertTriangle className="w-4 h-4" />{loadMessage}</div>
                  </td>
                </tr>
              )}
              {!loading && loadState === 'empty' && filteredCandidates.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-10 px-4 text-center text-slate-400">
                    {loadMessage} Frontend catalogue demo rows are not shown as pipeline discoveries.
                  </td>
                </tr>
              )}
              {!loading && loadState === 'ok' && filteredCandidates.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-10 px-4 text-center text-slate-400">
                    No candidates match the current filters.
                  </td>
                </tr>
              )}
              {filteredCandidates.map((c) => {
                const isCandidate = c.koi_pdisposition === 'CANDIDATE';
                const isConfirmed = c.koi_disposition === 'CONFIRMED';
                return (
                  <tr key={c.koi_name} className="hover:bg-space-850/60 transition-colors group">
                    <td className="py-3.5 px-4">
                      <div className="font-bold text-slate-100 flex items-center gap-1.5">
                        {c.kepid}
                        {c.kepid === 10797460 && (
                          <span className="px-1.5 py-0.2 rounded text-[10px] bg-cyan-950 text-cyan-400 border border-cyan-800" title="Verified Day 1 FITS Target">
                            PILOT FITS
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-cyan-400 font-semibold">{c.koi_name}</div>
                      {c.kepler_name && (
                        <div className="text-[10px] text-slate-400 italic">{c.kepler_name}</div>
                      )}
                    </td>

                    <td className="py-3.5 px-4">
                      <div className="flex flex-col gap-1 items-start">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                            isCandidate
                              ? 'bg-cyan-950/80 text-cyan-300 border-cyan-800'
                              : 'bg-rose-950/60 text-rose-300 border-rose-800'
                          }`}
                        >
                          {c.koi_pdisposition}
                        </span>
                        {isConfirmed && (
                          <span className="text-[10px] text-emerald-400 font-semibold flex items-center gap-1">
                            ✓ CONFIRMED
                          </span>
                        )}
                      </div>
                    </td>

                    <td className="py-3.5 px-4 text-slate-200">
                      <div>{c.period_days.toFixed(5)}</div>
                      <div className="text-[10px] text-slate-500">±{c.period_err.toFixed(6)}</div>
                    </td>

                    <td className="py-3.5 px-4 text-slate-300">
                      <div>{c.epoch_bkjd.toFixed(4)}</div>
                    </td>

                    <td className="py-3.5 px-4 text-slate-300">
                      <div>{c.duration_hrs.toFixed(2)}</div>
                    </td>

                    <td className="py-3.5 px-4 text-cyan-300 font-semibold">
                      <div>{c.depth_ppm.toFixed(1)}</div>
                      <div className="text-[10px] text-slate-500">{(c.depth_ppm / 10000).toFixed(3)}%</div>
                    </td>

                    <td className="py-3.5 px-4 text-slate-200 font-bold">
                      {c.planet_radius_earth.toFixed(2)}
                    </td>

                    <td className="py-3.5 px-4">
                      <span className={`font-semibold ${c.snr > 100 ? 'text-emerald-400' : 'text-slate-300'}`}>
                        {c.snr.toFixed(1)}
                      </span>
                    </td>

                    <td className="py-3.5 px-4 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <button
                          onClick={() => setInspectedCandidate(c)}
                          className="px-2.5 py-1.5 rounded bg-space-800 hover:bg-space-700 text-slate-300 text-[11px] transition-colors border border-slate-700"
                        >
                          Details
                        </button>
                        <button
                          onClick={() => onSelectCandidateForAnalysis(c)}
                          className="px-2.5 py-1.5 rounded bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-[11px] transition-colors flex items-center gap-1 shadow-glow-cyan"
                        >
                          <Activity className="w-3 h-3" /> Analyze
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Target Details Modal */}
      {inspectedCandidate && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md">
          <div className="bg-space-900 border border-slate-800 rounded-2xl w-full max-w-2xl p-6 shadow-2xl relative font-mono">
            <button
              onClick={() => setInspectedCandidate(null)}
              className="absolute top-5 right-5 text-slate-400 hover:text-white p-1 rounded-lg bg-space-800"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center gap-3 mb-4 pb-3 border-b border-slate-800">
              <span className="w-3 h-3 rounded-full bg-cyan-400 animate-pulse"></span>
              <h3 className="text-lg font-bold text-white">
                {inspectedCandidate.koi_name} — KEPID {inspectedCandidate.kepid}
              </h3>
              {inspectedCandidate.kepler_name && (
                <span className="px-2 py-0.5 rounded text-xs bg-cyan-950 text-cyan-300 border border-cyan-800">
                  {inspectedCandidate.kepler_name}
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs mb-6">
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Orbital Period:</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.period_days} days</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Transit Epoch (t₀):</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.epoch_bkjd} BKJD</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Transit Depth:</span>
                <div className="text-sm font-bold text-cyan-300 mt-0.5">{inspectedCandidate.depth_ppm} ppm</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Transit Duration:</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.duration_hrs} hours</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Planet Radius:</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.planet_radius_earth} R⊕</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Host Star Teff:</span>
                <div className="text-sm font-bold text-amber-300 mt-0.5">{inspectedCandidate.teff_kelvin} K</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Stellar Radius:</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.stellar_radius_solar} R☉</div>
              </div>
              <div className="bg-space-950 p-3 rounded-xl border border-slate-800">
                <span className="text-slate-400">Surface Gravity (log g):</span>
                <div className="text-sm font-bold text-white mt-0.5">{inspectedCandidate.logg} cgs</div>
              </div>
            </div>

            <div className="bg-space-950 p-4 rounded-xl border border-slate-800 text-xs text-slate-300 space-y-2 mb-6">
              <div className="font-bold text-cyan-400 flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4 text-emerald-400" /> Data Provenance
              </div>
              <div>Source: {inspectedCandidate.provenance.source}</div>
              <div>Catalogue Snapshot: {inspectedCandidate.provenance.catalog_snapshot}</div>
              <div>Kepler Observation Quarters: {inspectedCandidate.quarters.join(', ')}</div>
            </div>

            <div className="flex justify-end gap-3">
              <button
                onClick={() => setInspectedCandidate(null)}
                className="px-4 py-2 rounded-xl bg-space-800 hover:bg-space-700 text-slate-300 text-xs"
              >
                Close
              </button>
              <button
                onClick={() => {
                  onSelectCandidateForAnalysis(inspectedCandidate);
                  setInspectedCandidate(null);
                }}
                className="px-5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs flex items-center gap-2"
              >
                <Activity className="w-4 h-4" /> Open in Transit Analysis Studio
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
