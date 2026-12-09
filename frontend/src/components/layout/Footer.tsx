import React from 'react';
import { Database, ShieldCheck, ExternalLink } from 'lucide-react';

export const Footer: React.FC = () => {
  return (
    <footer className="mt-20 border-t border-slate-800 bg-space-950 text-slate-400 py-10 font-mono text-xs">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8 mb-8">
          {/* Col 1 */}
          <div className="space-y-2 md:col-span-2">
            <div className="flex items-center gap-2 text-white font-bold text-sm">
              <span className="w-2 h-2 rounded-full bg-cyan-400"></span>
              ASTROTRANSIT RESEARCH PLATFORM
            </div>
            <p className="text-slate-400 text-xs font-sans leading-relaxed">
              Independent exoplanet transit candidate search and 1D CNN classification platform.
              Operates exclusively on authentic NASA Kepler long-cadence observations and KOI dispositions.
              Adheres strictly to scientific integrity protocols without synthetic or fabricated data claims.
            </p>
          </div>

          {/* Col 2: Data Sources */}
          <div className="space-y-2">
            <div className="text-slate-200 font-semibold flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-cyan-400" /> Astronomical Sources
            </div>
            <ul className="space-y-1.5 text-slate-400">
              <li>
                <a
                  href="https://archive.stsci.edu/kepler/"
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-cyan-400 transition-colors flex items-center gap-1"
                >
                  NASA MAST Archive <ExternalLink className="w-3 h-3" />
                </a>
              </li>
              <li>
                <a
                  href="https://exoplanetarchive.ipac.caltech.edu"
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-cyan-400 transition-colors flex items-center gap-1"
                >
                  NASA Exoplanet Archive <ExternalLink className="w-3 h-3" />
                </a>
              </li>
              <li>Kepler Archive KDMC-10008-006</li>
            </ul>
          </div>

          {/* Col 3: Scientific Integrity */}
          <div className="space-y-2">
            <div className="text-slate-200 font-semibold flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" /> Scientific Integrity
            </div>
            <p className="text-[11px] text-slate-400 leading-normal">
              Zero fabrication policy. All metrics trace directly to executed reproducible pipelines and checksummed SHA-256 artifacts.
            </p>
            <div className="text-[10px] text-slate-500">
              KEPID Disjoint Split Protocol • D-001 Supervised Policy
            </div>
          </div>
        </div>

        <div className="pt-6 border-t border-slate-900 flex flex-wrap items-center justify-between gap-4 text-[11px] text-slate-500">
          <div>
            ASTROTRANSIT &bull; Independent Kepler Transit Analysis Pipeline &bull; 2026
          </div>
          <div className="flex gap-4">
            <span>Time System: BKJD (TDB Barycentric)</span>
            <span>Cadence: 29.4 min Long Cadence</span>
          </div>
        </div>
      </div>
    </footer>
  );
};
