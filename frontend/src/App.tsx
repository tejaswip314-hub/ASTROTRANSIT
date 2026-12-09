import React, { useState, useEffect } from 'react';
import { Navbar, NavTab } from './components/layout/Navbar';
import { Footer } from './components/layout/Footer';
import { OverviewDashboard } from './pages/OverviewDashboard';
import { CandidateExplorer } from './pages/CandidateExplorer';
import { TransitAnalysis } from './pages/TransitAnalysis';
import { SimulatorPage } from './pages/SimulatorPage';
import { MachineLearningPage } from './pages/MachineLearningPage';
import { DataProvenancePage } from './pages/DataProvenancePage';
import { Candidate, BackendHealth, BackendReadiness } from './types';
import { apiClient } from './api/client';
import { KEPLER_CANDIDATES } from './data/astroData';

type ReadinessState =
  | BackendReadiness
  | { status: 'offline'; pipeline_available: false; model_loadable: false; notes: string[] };

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [selectedCandidate, setSelectedCandidate] = useState<Candidate | null>(KEPLER_CANDIDATES[0]);
  const [health, setHealth] = useState<BackendHealth>({ status: 'offline', model_loaded: false });
  const [readiness, setReadiness] = useState<ReadinessState>({
    status: 'offline',
    pipeline_available: false,
    model_loadable: false,
    notes: ['Readiness not checked yet.'],
  });

  // Initial backend health/readiness check
  useEffect(() => {
    let mounted = true;
    async function check() {
      const [h, r] = await Promise.all([apiClient.getHealth(), apiClient.getReady()]);
      if (!mounted) return;
      setHealth(h);
      setReadiness(r);
    }
    check();
    return () => {
      mounted = false;
    };
  }, []);

  const handleSelectCandidateForAnalysis = (c: Candidate) => {
    setSelectedCandidate(c);
    setActiveTab('transit');
  };

  return (
    <div className="min-h-screen flex flex-col bg-space-950 text-slate-100 font-sans selection:bg-cyan-500/20 selection:text-cyan-300">
      {/* Navigation */}
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        readiness={readiness}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'overview' && (
          <OverviewDashboard onNavigate={setActiveTab} health={health} readiness={readiness} />
        )}
        {activeTab === 'explorer' && (
          <CandidateExplorer onSelectCandidateForAnalysis={handleSelectCandidateForAnalysis} />
        )}
        {activeTab === 'transit' && (
          <TransitAnalysis
            selectedCandidate={selectedCandidate}
            onSelectCandidate={setSelectedCandidate}
          />
        )}
        {activeTab === 'simulator' && (
          <SimulatorPage />
        )}
        {activeTab === 'ml' && (
          <MachineLearningPage />
        )}
        {activeTab === 'provenance' && (
          <DataProvenancePage />
        )}
      </main>

      {/* Footer */}
      <Footer />
    </div>
  );
};
