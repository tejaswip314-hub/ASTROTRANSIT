import React, { useState } from 'react';
import { Database, FileCheck, Hash, Lock, CheckCircle2, ShieldCheck } from 'lucide-react';
import { VERIFIED_FITS_PROVENANCE, CATALOGUE_SNAPSHOT_METADATA, KEPLER_QUALITY_BITS, VERIFIED_DOWNLOAD_MANIFEST } from '../data/astroData';

export const DataProvenancePage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'fits' | 'catalogue' | 'quality'>('fits');

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <Database className="w-6 h-6 text-cyan-400" />
              <h1 className="text-2xl font-bold text-white tracking-tight">Data Provenance & Traceability</h1>
            </div>
            <p className="text-xs text-slate-400 font-mono mt-1">
              End-to-End Cryptographic Traceability • NASA MAST Archives • Kepler Archive Manual Verification
            </p>
          </div>

          {/* Navigation Tabs */}
          <div className="flex items-center gap-1.5 bg-space-950 p-1 rounded-xl border border-slate-800 font-mono text-xs">
            <button
              onClick={() => setActiveTab('fits')}
              className={`px-3 py-1.5 rounded-lg transition-colors ${
                activeTab === 'fits' ? 'bg-cyan-600 text-white font-bold' : 'text-slate-400 hover:text-white'
              }`}
            >
              FITS Products
            </button>
            <button
              onClick={() => setActiveTab('catalogue')}
              className={`px-3 py-1.5 rounded-lg transition-colors ${
                activeTab === 'catalogue' ? 'bg-cyan-600 text-white font-bold' : 'text-slate-400 hover:text-white'
              }`}
            >
              KOI Catalogue
            </button>
            <button
              onClick={() => setActiveTab('quality')}
              className={`px-3 py-1.5 rounded-lg transition-colors ${
                activeTab === 'quality' ? 'bg-cyan-600 text-white font-bold' : 'text-slate-400 hover:text-white'
              }`}
            >
              Quality Bit Mask
            </button>
          </div>
        </div>
      </div>

      {/* Tab 1: FITS Product Verification */}
      {activeTab === 'fits' && (
        <div className="space-y-6">
          <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl font-mono text-xs">
            <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <FileCheck className="w-5 h-5 text-emerald-400" />
                <h3 className="text-base font-bold text-white">Verified Primary FITS Product (Day 1 Evidence)</h3>
              </div>
              <span className="px-2.5 py-0.5 rounded text-[11px] bg-emerald-950 text-emerald-300 border border-emerald-800">
                CHECKSUM VERIFIED
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-2">
                <div className="text-slate-400">Target Identifier (KEPID):</div>
                <div className="text-base font-bold text-cyan-300">KIC {VERIFIED_FITS_PROVENANCE.kepid}</div>
                <div className="text-[11px] text-slate-400">Target Name: KOI-288 (Kepler-204)</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-2">
                <div className="text-slate-400">File Name:</div>
                <div className="text-sm font-bold text-white break-all">{VERIFIED_FITS_PROVENANCE.file_name}</div>
                <div className="text-[11px] text-slate-400">Observation Quarter: Q{VERIFIED_FITS_PROVENANCE.quarter} (Long Cadence)</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-2">
                <div className="text-slate-400">Payload Integrity & Size:</div>
                <div className="text-sm font-bold text-white">{VERIFIED_FITS_PROVENANCE.file_size_bytes.toLocaleString()} bytes</div>
                <div className="text-[11px] text-slate-400">3 HDUs • 4,354 Observation Rows</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-2">
                <div className="text-slate-400">Time System & Quality Columns:</div>
                <div className="text-sm font-bold text-cyan-300">{VERIFIED_FITS_PROVENANCE.time_system}</div>
                <div className="text-[11px] text-slate-400">SAP_QUALITY: Present • QUALITY: Absent</div>
              </div>
            </div>

            {/* SHA-256 Hash Display */}
            <div className="bg-space-950 p-4 rounded-xl border border-slate-800">
              <div className="flex items-center gap-2 text-slate-400 text-xs mb-1.5 font-bold">
                <Lock className="w-3.5 h-3.5 text-cyan-400" /> Cryptographic SHA-256 Checksum:
              </div>
              <div className="p-2.5 rounded-lg bg-space-900 border border-slate-800 text-cyan-400 text-xs break-all select-all font-mono">
                {VERIFIED_FITS_PROVENANCE.sha256}
              </div>
              <div className="text-[11px] text-slate-500 mt-2">
                Origin: {VERIFIED_FITS_PROVENANCE.origin} • Verified Date: {VERIFIED_FITS_PROVENANCE.verified_timestamp}
              </div>
            </div>
          </div>

          {/* Pilot 30-KEPID Download Manifest (471 Verified Products) */}
          <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl font-mono text-xs">
            <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-5 h-5 text-cyan-400" />
                <h3 className="text-base font-bold text-white">Pilot Acquisition Download Manifest (471 Verified FITS)</h3>
              </div>
              <span className="px-2.5 py-0.5 rounded text-[11px] bg-cyan-950 text-cyan-300 border border-cyan-800">
                471 / 471 VERIFIED
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-1">
                <div className="text-slate-400">Total Products Verified:</div>
                <div className="text-2xl font-bold text-white">{VERIFIED_DOWNLOAD_MANIFEST.verified_fits_count} Files</div>
                <div className="text-[11px] text-slate-400">{VERIFIED_DOWNLOAD_MANIFEST.target_kepids_count} unique KEPID stars</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-1">
                <div className="text-slate-400">Acquisition Policy:</div>
                <div className="text-xs font-bold text-cyan-300">{VERIFIED_DOWNLOAD_MANIFEST.collection}</div>
                <div className="text-[11px] text-slate-400">{VERIFIED_DOWNLOAD_MANIFEST.quarter_selection}</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-1">
                <div className="text-slate-400">Verified Timestamp:</div>
                <div className="text-xs font-bold text-emerald-400">{VERIFIED_DOWNLOAD_MANIFEST.verification_timestamp_utc}</div>
                <div className="text-[11px] text-slate-400">Retrieved from MAST API</div>
              </div>
            </div>

            <div className="bg-space-950 p-4 rounded-xl border border-slate-800 space-y-2">
              <div className="flex items-center gap-2 text-slate-400 text-xs font-bold">
                <Hash className="w-3.5 h-3.5 text-cyan-400" /> Manifest File &amp; Cryptographic SHA-256 Checksum:
              </div>
              <div className="text-white text-xs">{VERIFIED_DOWNLOAD_MANIFEST.manifest_id}</div>
              <div className="p-2.5 rounded-lg bg-space-900 border border-slate-800 text-cyan-400 text-xs break-all select-all font-mono">
                {VERIFIED_DOWNLOAD_MANIFEST.manifest_sha256}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Tab 2: KOI Catalogue Verification */}
      {activeTab === 'catalogue' && (
        <div className="space-y-6">
          <div className="bg-space-900 border border-slate-800 rounded-2xl p-6 shadow-xl font-mono text-xs">
            <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <Database className="w-5 h-5 text-cyan-400" />
                <h3 className="text-base font-bold text-white">KOI Catalogue Snapshot Verification</h3>
              </div>
              <span className="px-2.5 py-0.5 rounded text-[11px] bg-cyan-950 text-cyan-300 border border-cyan-800">
                P-DISPOSITION PINNED
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
              <div className="bg-space-950 p-4 rounded-xl border border-slate-800">
                <div className="text-slate-400 mb-1">Total Catalogue Rows:</div>
                <div className="text-2xl font-bold text-white">{CATALOGUE_SNAPSHOT_METADATA.row_count.toLocaleString()}</div>
                <div className="text-[11px] text-slate-400 mt-1">Unique KOI objects</div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800">
                <div className="text-slate-400 mb-1">koi_pdisposition (D-001):</div>
                <div className="text-lg font-bold text-cyan-300">
                  {CATALOGUE_SNAPSHOT_METADATA.disposition_counts.koi_pdisposition.CANDIDATE} CANDIDATES
                </div>
                <div className="text-xs text-rose-300 mt-0.5">
                  {CATALOGUE_SNAPSHOT_METADATA.disposition_counts.koi_pdisposition.FALSE_POSITIVE} FALSE POSITIVES
                </div>
              </div>

              <div className="bg-space-950 p-4 rounded-xl border border-slate-800">
                <div className="text-slate-400 mb-1">Snapshot File & Size:</div>
                <div className="text-xs font-bold text-white truncate">{CATALOGUE_SNAPSHOT_METADATA.file_name}</div>
                <div className="text-[11px] text-slate-400 mt-1">925,231 bytes</div>
              </div>
            </div>

            <div className="bg-space-950 p-4 rounded-xl border border-slate-800">
              <div className="flex items-center gap-2 text-slate-400 text-xs mb-1.5 font-bold">
                <Hash className="w-3.5 h-3.5 text-cyan-400" /> Snapshot SHA-256 Checksum:
              </div>
              <div className="p-2.5 rounded-lg bg-space-900 border border-slate-800 text-cyan-400 text-xs break-all select-all font-mono">
                {CATALOGUE_SNAPSHOT_METADATA.sha256}
              </div>
              <div className="text-[11px] text-slate-500 mt-2">
                Retrieval: {CATALOGUE_SNAPSHOT_METADATA.retrieval_timestamp} via Caltech IPAC TAP service
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Tab 3: Kepler Quality Bit Mask Table */}
      {activeTab === 'quality' && (
        <div className="bg-space-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl font-mono text-xs">
          <div className="p-5 border-b border-slate-800 bg-space-950/60 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-bold text-white">Kepler Archive Quality Bit Table</h3>
              <p className="text-slate-400 text-[11px] mt-0.5">
                Transcribed from Kepler Archive Manual KDMC-10008-006 Table 2-3 (with KSCI-19116-002 Bit 20 erratum verified)
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead className="bg-space-950 text-slate-400 border-b border-slate-800 select-none">
                <tr>
                  <th className="py-2.5 px-4">Bit</th>
                  <th className="py-2.5 px-4">Decimal Value</th>
                  <th className="py-2.5 px-4">Hex Mask</th>
                  <th className="py-2.5 px-4">Flag Name</th>
                  <th className="py-2.5 px-4">Description</th>
                  <th className="py-2.5 px-4">Pipeline Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {KEPLER_QUALITY_BITS.map((qb) => {
                  const isReject = qb.action === 'reject';
                  return (
                    <tr key={qb.bit} className="hover:bg-space-850/60 transition-colors">
                      <td className="py-2.5 px-4 font-bold text-slate-200">{qb.bit}</td>
                      <td className="py-2.5 px-4 text-cyan-400">{qb.value.toLocaleString()}</td>
                      <td className="py-2.5 px-4 text-slate-400">{qb.hex}</td>
                      <td className="py-2.5 px-4 font-semibold text-white">{qb.name}</td>
                      <td className="py-2.5 px-4 text-slate-300">
                        {qb.description}
                        {qb.source_note && (
                          <div className="text-[10px] text-amber-400 mt-0.5">★ {qb.source_note}</div>
                        )}
                      </td>
                      <td className="py-2.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                            isReject
                              ? 'bg-rose-950/80 text-rose-300 border-rose-800'
                              : 'bg-space-800 text-slate-300 border-slate-700'
                          }`}
                        >
                          {isReject ? 'REJECT CADENCE' : 'FLAG / RETAIN'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
