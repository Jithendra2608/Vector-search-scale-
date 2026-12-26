"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BookOpen, Gauge, Library, Search, Sparkles, Upload } from "lucide-react";
import Pipeline from "@/components/Pipeline";
import {
  BENCH_STEPS,
  INGEST_STEPS,
  MEMORY_MODES,
  SAMPLE_QUESTIONS,
  SEARCH_STEPS,
  libraryStatusLabel,
  memoryLabel,
} from "@/lib/labels";
import {
  BenchmarkResponse,
  CollectionStatus,
  IngestResponse,
  PipelineStep,
  SearchResponse,
  fetchStatus,
  ingestSyntheticData,
  runQuantizationComparison,
  runSingleBenchmark,
  searchLibrary,
  uploadDatasetFile,
} from "@/services/api";

function advanceSteps(base: PipelineStep[], tick: number): PipelineStep[] {
  return base.map((step, index) => {
    if (index < tick) return { ...step, status: "done" };
    if (index === tick) return { ...step, status: "active" };
    return { ...step, status: "pending" };
  });
}

function markDone(steps: PipelineStep[]): PipelineStep[] {
  return steps.map((step) => ({ ...step, status: step.status === "error" ? "error" : "done" }));
}

export default function HomePage() {
  const [status, setStatus] = useState<CollectionStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingIngest, setLoadingIngest] = useState(false);
  const [loadingBench, setLoadingBench] = useState(false);
  const [loadingSearch, setLoadingSearch] = useState(false);
  const [ingestStats, setIngestStats] = useState<IngestResponse | null>(null);
  const [numDocs, setNumDocs] = useState(400);
  const [chunkSize, setChunkSize] = useState(80);
  const [overlap, setOverlap] = useState(15);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [graphDensity, setGraphDensity] = useState(16);
  const [indexCare, setIndexCare] = useState(100);
  const [memoryMode, setMemoryMode] = useState<"none" | "sq8" | "bq">("none");
  const [topK, setTopK] = useState(10);
  const [numQueries, setNumQueries] = useState(20);
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [singleResult, setSingleResult] = useState<BenchmarkResponse | null>(null);
  const [comparisonResult, setComparisonResult] = useState<Record<"none" | "sq8" | "bq", BenchmarkResponse> | null>(
    null
  );
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [ingestSteps, setIngestSteps] = useState<PipelineStep[]>(INGEST_STEPS);
  const [benchSteps, setBenchSteps] = useState<PipelineStep[]>(BENCH_STEPS);
  const [searchSteps, setSearchSteps] = useState<PipelineStep[]>(SEARCH_STEPS);
  const [showTech, setShowTech] = useState(false);

  const refreshStatus = useCallback(async () => {
    try {
      const data = await fetchStatus();
      setStatus(data);
    } catch {
      setStatus({ exists: false, points_count: 0, status: "offline", online: false });
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => void refreshStatus(), 15000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    if (!loadingIngest && !loadingBench && !loadingSearch) return;
    const templates = loadingIngest ? INGEST_STEPS : loadingSearch ? SEARCH_STEPS : BENCH_STEPS;
    const setter = loadingIngest ? setIngestSteps : loadingSearch ? setSearchSteps : setBenchSteps;
    let tick = 0;
    setter(advanceSteps(templates, 0));
    const timer = window.setInterval(() => {
      tick = Math.min(tick + 1, templates.length - 1);
      setter(advanceSteps(templates, tick));
    }, 1100);
    return () => window.clearInterval(timer);
  }, [loadingIngest, loadingBench, loadingSearch]);

  const hasLibrary = Boolean(status?.exists && (status.points_count || 0) > 0);

  const handleSynthetic = async () => {
    setError(null);
    setLoadingIngest(true);
    try {
      const res = await ingestSyntheticData(numDocs, chunkSize, overlap, true);
      setIngestStats(res);
      setIngestSteps(res.pipeline?.length ? markDone(res.pipeline) : markDone(INGEST_STEPS));
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load sample documents.");
    } finally {
      setLoadingIngest(false);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setError(null);
    setLoadingIngest(true);
    try {
      const res = await uploadDatasetFile(selectedFile, chunkSize, overlap, true);
      setIngestStats(res);
      setIngestSteps(res.pipeline?.length ? markDone(res.pipeline) : markDone(INGEST_STEPS));
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not upload that file.");
    } finally {
      setLoadingIngest(false);
    }
  };

  const handleRunSingle = async () => {
    setError(null);
    setLoadingBench(true);
    try {
      const res = await runSingleBenchmark({
        m: graphDensity,
        ef_construct: indexCare,
        quantization: memoryMode,
        top_k: topK,
        num_queries: numQueries,
      });
      setSingleResult(res);
      setComparisonResult(null);
      setBenchSteps(res.pipeline?.length ? markDone(res.pipeline) : markDone(BENCH_STEPS));
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The speed test could not finish.");
    } finally {
      setLoadingBench(false);
    }
  };

  const handleCompare = async () => {
    setError(null);
    setLoadingBench(true);
    try {
      const res = await runQuantizationComparison({
        m: graphDensity,
        ef_construct: indexCare,
        top_k: topK,
        num_queries: numQueries,
      });
      setComparisonResult(res.profiles);
      setSingleResult(res.profiles[memoryMode]);
      setBenchSteps(res.profiles.none.pipeline?.length ? markDone(res.profiles.none.pipeline) : markDone(BENCH_STEPS));
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The comparison could not finish.");
    } finally {
      setLoadingBench(false);
    }
  };

  const handleSearch = async () => {
    setError(null);
    setLoadingSearch(true);
    try {
      const res = await searchLibrary(question, 5);
      setSearchResult(res);
      setSearchSteps(res.pipeline?.length ? markDone(res.pipeline) : markDone(SEARCH_STEPS));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search could not finish.");
    } finally {
      setLoadingSearch(false);
    }
  };

  const multiChartData = useMemo(() => {
    if (!comparisonResult) return null;
    const baseline = comparisonResult.none?.pareto_sweep || [];
    return baseline.map((pt, idx) => ({
      thoroughness: `Look ${pt.ef_search}`,
      "Full quality": +((comparisonResult.none.pareto_sweep[idx]?.mean_recall || 0) * 100).toFixed(1),
      Compact: +((comparisonResult.sq8?.pareto_sweep[idx]?.mean_recall || 0) * 100).toFixed(1),
      Tiny: +((comparisonResult.bq?.pareto_sweep[idx]?.mean_recall || 0) * 100).toFixed(1),
    }));
  }, [comparisonResult]);

  const memoryBarData = comparisonResult
    ? [
        {
          name: "Full quality",
          Snippets: comparisonResult.none.memory_footprint.active_vector_kb,
          "Search map": comparisonResult.none.memory_footprint.hnsw_graph_kb,
        },
        {
          name: "Compact",
          Snippets: comparisonResult.sq8.memory_footprint.active_vector_kb,
          "Search map": comparisonResult.sq8.memory_footprint.hnsw_graph_kb,
        },
        {
          name: "Tiny",
          Snippets: comparisonResult.bq.memory_footprint.active_vector_kb,
          "Search map": comparisonResult.bq.memory_footprint.hnsw_graph_kb,
        },
      ]
    : [];

  return (
    <div className="min-h-screen px-4 py-6 md:px-8">
      <header className="max-w-7xl mx-auto mb-8 flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-sm text-teal font-semibold tracking-wide uppercase">Resume project · semantic search lab</p>
          <h1 className="text-3xl md:text-4xl font-bold text-ink mt-1">Lumen Search Lab</h1>
          <p className="text-ink-soft mt-2 max-w-2xl">
            Load a document library, watch every step, ask a question, then see the trade-off between
            <strong> finding the right match</strong> and <strong> answering quickly</strong>.
          </p>
        </div>
        <div className="card px-4 py-3 flex items-center gap-3 min-w-56">
          <Library className="text-teal" />
          <div>
            <p className="text-xs text-ink-soft">Library size</p>
            <p className="font-semibold">
              {(status?.points_count || 0).toLocaleString()} snippets
              <span className="ml-2 text-xs font-medium text-teal">
                {libraryStatusLabel(status?.status, status?.online)}
              </span>
            </p>
          </div>
        </div>
      </header>

      {error && (
        <div className="max-w-7xl mx-auto mb-4 rounded-2xl bg-coral/15 text-coral px-4 py-3 text-sm">{error}</div>
      )}

      <main className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 space-y-6">
          <section className="card p-5 space-y-4">
            <h2 className="font-semibold flex items-center gap-2">
              <Upload className="w-4 h-4 text-coral" /> 1. Add documents
            </h2>
            <label className="block text-sm text-ink-soft">
              Sample library size: <span className="text-ink font-semibold">{numDocs} notes</span>
              <input
                type="range"
                min={100}
                max={2000}
                step={100}
                value={numDocs}
                onChange={(e) => setNumDocs(Number(e.target.value))}
                className="w-full mt-2"
              />
            </label>
            <label className="block text-sm text-ink-soft">
              Snippet length: <span className="text-ink font-semibold">{chunkSize} words</span>
              <input
                type="range"
                min={40}
                max={200}
                step={10}
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value))}
                className="w-full mt-2"
              />
            </label>
            <label className="block text-sm text-ink-soft">
              Overlap between snippets: <span className="text-ink font-semibold">{overlap} words</span>
              <input
                type="range"
                min={0}
                max={Math.max(0, chunkSize - 5)}
                step={5}
                value={Math.min(overlap, chunkSize - 5)}
                onChange={(e) => setOverlap(Number(e.target.value))}
                className="w-full mt-2"
              />
            </label>
            <button
              onClick={() => void handleSynthetic()}
              disabled={loadingIngest}
              className="w-full py-2.5 rounded-xl bg-teal text-white font-medium disabled:opacity-50"
            >
              {loadingIngest ? "Building the library..." : "Load a sample library"}
            </button>
            <div className="pt-2 border-t border-mist">
              <p className="text-xs text-ink-soft mb-2">Or upload your own CSV / JSON</p>
              <div className="flex gap-2">
                <input
                  type="file"
                  accept=".csv,.json"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                  className="text-xs file:mr-2 file:rounded-lg file:border-0 file:bg-mist file:px-3 file:py-1.5"
                />
                <button
                  onClick={() => void handleUpload()}
                  disabled={!selectedFile || loadingIngest}
                  className="px-3 py-1.5 bg-ink text-white rounded-lg text-xs disabled:opacity-40"
                >
                  Upload
                </button>
              </div>
            </div>
            {ingestStats && (
              <p className="text-xs text-ink-soft">
                Loaded {ingestStats.documents_received} documents into {ingestStats.total_vectors_ingested} snippets
                at {ingestStats.throughput_vectors_per_sec} snippets/sec.
              </p>
            )}
          </section>

          <section className="card p-5 space-y-4">
            <h2 className="font-semibold flex items-center gap-2">
              <Search className="w-4 h-4 text-sky" /> 2. Ask a question
            </h2>
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              rows={3}
              className="w-full rounded-xl border border-mist px-3 py-2 text-sm"
              placeholder="Ask anything about the library..."
            />
            <div className="flex flex-wrap gap-2">
              {SAMPLE_QUESTIONS.map((sample) => (
                <button
                  key={sample}
                  onClick={() => setQuestion(sample)}
                  className="text-xs px-3 py-1 rounded-full bg-mist text-ink-soft"
                >
                  {sample}
                </button>
              ))}
            </div>
            <button
              onClick={() => void handleSearch()}
              disabled={loadingSearch || !hasLibrary}
              className="w-full py-2.5 rounded-xl bg-sky text-white font-medium disabled:opacity-50"
            >
              {loadingSearch ? "Searching..." : hasLibrary ? "Find matching snippets" : "Add documents first"}
            </button>
          </section>

          <section className="card p-5 space-y-4">
            <h2 className="font-semibold flex items-center gap-2">
              <Gauge className="w-4 h-4 text-gold" /> 3. Speed & accuracy test
            </h2>
            <label className="block text-sm text-ink-soft">
              Search-map density: <span className="text-ink font-semibold">{graphDensity}</span>
              <input
                type="range"
                min={4}
                max={64}
                step={4}
                value={graphDensity}
                onChange={(e) => setGraphDensity(Number(e.target.value))}
                className="w-full mt-2"
              />
              <span className="text-xs">Higher = more connections, usually more accurate and a bit slower.</span>
            </label>
            <label className="block text-sm text-ink-soft">
              Build care: <span className="text-ink font-semibold">{indexCare}</span>
              <input
                type="range"
                min={16}
                max={256}
                step={16}
                value={indexCare}
                onChange={(e) => setIndexCare(Number(e.target.value))}
                className="w-full mt-2"
              />
            </label>
            <div>
              <p className="text-sm text-ink-soft mb-2">Memory saver</p>
              <div className="grid grid-cols-3 gap-2">
                {MEMORY_MODES.map((mode) => (
                  <button
                    key={mode.id}
                    onClick={() => setMemoryMode(mode.id)}
                    className={`rounded-xl px-2 py-2 text-xs border ${
                      memoryMode === mode.id ? "border-teal bg-teal/10 text-teal" : "border-mist text-ink-soft"
                    }`}
                  >
                    <div className="font-semibold">{mode.title}</div>
                    <div>{mode.hint}</div>
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <label className="text-xs text-ink-soft">
                Matches to check
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-mist px-2 py-1.5"
                />
              </label>
              <label className="text-xs text-ink-soft">
                Test questions
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={numQueries}
                  onChange={(e) => setNumQueries(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-mist px-2 py-1.5"
                />
              </label>
            </div>
            <button
              onClick={() => void handleRunSingle()}
              disabled={loadingBench || !hasLibrary}
              className="w-full py-2.5 rounded-xl bg-ink text-white font-medium disabled:opacity-50"
            >
              {loadingBench ? "Running the test..." : "Run this setup"}
            </button>
            <button
              onClick={() => void handleCompare()}
              disabled={loadingBench || !hasLibrary}
              className="w-full py-2.5 rounded-xl bg-coral text-white font-medium disabled:opacity-50"
            >
              Compare full vs compact vs tiny
            </button>
            <button onClick={() => setShowTech((v) => !v)} className="text-xs text-ink-soft underline">
              {showTech ? "Hide technical names" : "Show technical names"}
            </button>
            {showTech && (
              <p className="text-xs text-ink-soft leading-relaxed">
                Density is HNSW M, build care is efConstruction, memory modes are FP32 / scalar INT8 / binary
                quantization, and thoroughness is efSearch. The library is stored in Qdrant.
              </p>
            )}
          </section>
        </div>

        <div className="lg:col-span-8 space-y-6">
          <div className="grid md:grid-cols-3 gap-4">
            <Pipeline title="Adding documents" steps={ingestSteps} />
            <Pipeline title="Answering a question" steps={searchSteps} />
            <Pipeline title="Speed & accuracy test" steps={benchSteps} />
          </div>

          {!searchResult && !singleResult && (
            <section className="card p-8 text-center">
              <Sparkles className="mx-auto text-teal mb-3" />
              <h3 className="text-xl font-semibold">Start with a sample library</h3>
              <p className="text-ink-soft mt-2 max-w-xl mx-auto">
                You will see each stage light up: receive text, split snippets, turn them into meaning, then search.
                That story is the resume-ready part — not just charts.
              </p>
            </section>
          )}

          {searchResult && (
            <section className="card p-5">
              <h3 className="font-semibold flex items-center gap-2 mb-3">
                <BookOpen className="w-4 h-4 text-sky" /> Closest snippets
              </h3>
              <div className="space-y-3">
                {searchResult.results.map((hit) => (
                  <article key={hit.rank} className="rounded-2xl bg-mist/60 p-3">
                    <div className="flex justify-between text-xs text-ink-soft mb-1">
                      <span>Match {hit.rank}</span>
                      <span>{hit.match_pct}% similar</span>
                    </div>
                    <p className="text-sm leading-relaxed">{hit.text}</p>
                  </article>
                ))}
                {searchResult.results.length === 0 && (
                  <p className="text-sm text-ink-soft">No matches yet. Try another question.</p>
                )}
              </div>
            </section>
          )}

          {singleResult && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="card p-4">
                <p className="text-xs text-ink-soft">Memory saved</p>
                <p className="text-2xl font-bold text-teal">{singleResult.memory_footprint.compression_ratio}x</p>
              </div>
              <div className="card p-4">
                <p className="text-xs text-ink-soft">Best right-match rate</p>
                <p className="text-2xl font-bold text-ink">
                  {(Math.max(0, ...singleResult.pareto_sweep.map((p) => p.mean_recall)) * 100).toFixed(1)}%
                </p>
              </div>
              <div className="card p-4">
                <p className="text-xs text-ink-soft">Snappiest slower-search wait</p>
                <p className="text-2xl font-bold text-coral">
                  {singleResult.pareto_sweep.length
                    ? Math.min(...singleResult.pareto_sweep.map((p) => p.p95_latency_ms))
                    : 0}{" "}
                  ms
                </p>
              </div>
              <div className="card p-4">
                <p className="text-xs text-ink-soft">Map rebuild</p>
                <p className="text-2xl font-bold text-sky">{singleResult.configuration.index_rebuild_time_sec}s</p>
                <p className="text-[11px] text-ink-soft">{memoryLabel(singleResult.configuration.quantization)}</p>
              </div>
            </div>
          )}

          {singleResult && !comparisonResult && (
            <section className="card p-5">
              <h3 className="font-semibold mb-3">Does looking further help?</h3>
              <p className="text-xs text-ink-soft mb-4">
                Each point is a thoroughness level. Teal is how often we find the right matches. Gold is wait time.
              </p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={singleResult.pareto_sweep}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e7eef5" />
                    <XAxis dataKey="ef_search" tickFormatter={(v) => `Look ${v}`} stroke="#5d6b80" />
                    <YAxis yAxisId="left" domain={[0, 1]} stroke="#2a9d8f" />
                    <YAxis yAxisId="right" orientation="right" stroke="#e9c46a" />
                    <Tooltip />
                    <Legend />
                    <Line yAxisId="left" type="monotone" dataKey="mean_recall" name="Right-match rate" stroke="#2a9d8f" strokeWidth={3} />
                    <Line yAxisId="right" type="monotone" dataKey="p95_latency_ms" name="Slower-search wait (ms)" stroke="#e9c46a" strokeWidth={3} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          {comparisonResult && multiChartData && (
            <div className="grid md:grid-cols-2 gap-6">
              <section className="card p-5">
                <h3 className="font-semibold mb-3">Right-match rate by memory mode</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={multiChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e7eef5" />
                      <XAxis dataKey="thoroughness" stroke="#5d6b80" />
                      <YAxis domain={[0, 100]} stroke="#5d6b80" />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="Full quality" stroke="#4c8dff" strokeWidth={2.5} />
                      <Line type="monotone" dataKey="Compact" stroke="#2a9d8f" strokeWidth={2.5} />
                      <Line type="monotone" dataKey="Tiny" stroke="#e07a5f" strokeWidth={2.5} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
              <section className="card p-5">
                <h3 className="font-semibold mb-3">Memory used (KB)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={memoryBarData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e7eef5" />
                      <XAxis dataKey="name" stroke="#5d6b80" />
                      <YAxis stroke="#5d6b80" />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="Snippets" stackId="a" fill="#4c8dff" />
                      <Bar dataKey="Search map" stackId="a" fill="#2a9d8f" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          {singleResult && (
            <section className="card p-5 overflow-x-auto">
              <h3 className="font-semibold mb-3">Detailed results</h3>
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="text-ink-soft border-b border-mist">
                    <th className="py-2">Thoroughness</th>
                    <th>Right-match rate</th>
                    <th>Typical wait</th>
                    <th>Slower wait</th>
                    <th>Questions / sec</th>
                  </tr>
                </thead>
                <tbody>
                  {singleResult.pareto_sweep.map((row) => (
                    <tr key={row.ef_search} className="border-b border-mist/70">
                      <td className="py-2 font-medium">Look {row.ef_search}</td>
                      <td>{(row.mean_recall * 100).toFixed(1)}%</td>
                      <td>{row.p50_latency_ms} ms</td>
                      <td>{row.p95_latency_ms} ms</td>
                      <td>{row.qps}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
