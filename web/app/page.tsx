"use client";

import { useEffect, useMemo, useState } from "react";

type Job = {
  job_id: string;
  job_type: "ocr" | "query";
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  logs: string[];
  error?: string | null;
};

type Finding = {
  statement: string;
  is_breaking_regulation: boolean;
  why: string;
  evidence: Array<{
    source_chunk_id: string;
    document_name: string;
    page_number: number;
    score: number;
    method: string;
  }>;
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export default function Page() {
  const [ocrJobId, setOcrJobId] = useState<string | null>(null);
  const [queryJobId, setQueryJobId] = useState<string | null>(null);
  const [ocrJob, setOcrJob] = useState<Job | null>(null);
  const [queryJob, setQueryJob] = useState<Job | null>(null);
  const [findings, setFindings] = useState<Finding[]>([]);
  const [busy, setBusy] = useState(false);

  async function fetchJob(jobId: string): Promise<Job> {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
    if (!res.ok) throw new Error(`Failed to fetch job ${jobId}`);
    return (await res.json()) as Job;
  }

  async function startOCR() {
    setBusy(true);
    const res = await fetch(`${API_BASE}/api/jobs/ocr/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({})
    });
    setBusy(false);
    if (!res.ok) throw new Error("Failed to start OCR job");
    const data = (await res.json()) as { job_id: string };
    setOcrJobId(data.job_id);
  }

  async function startQuery() {
    setBusy(true);
    const res = await fetch(`${API_BASE}/api/jobs/query/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ top_k: 5 })
    });
    setBusy(false);
    if (!res.ok) throw new Error("Failed to start query job");
    const data = (await res.json()) as { job_id: string };
    setQueryJobId(data.job_id);
  }

  async function loadReport() {
    const res = await fetch(`${API_BASE}/api/report`);
    if (!res.ok) {
      setFindings([]);
      return;
    }
    const data = (await res.json()) as { findings: Finding[] };
    setFindings(data.findings);
  }

  useEffect(() => {
    if (!ocrJobId) return;
    const timer = setInterval(async () => {
      try {
        const job = await fetchJob(ocrJobId);
        setOcrJob(job);
        if (job.status === "completed" || job.status === "failed") clearInterval(timer);
      } catch {
        clearInterval(timer);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [ocrJobId]);

  useEffect(() => {
    if (!queryJobId) return;
    const timer = setInterval(async () => {
      try {
        const job = await fetchJob(queryJobId);
        setQueryJob(job);
        if (job.status === "completed") {
          clearInterval(timer);
          await loadReport();
        }
        if (job.status === "failed") clearInterval(timer);
      } catch {
        clearInterval(timer);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [queryJobId]);

  const mergedLogs = useMemo(() => {
    const lines = [...(ocrJob?.logs || []), ...(queryJob?.logs || [])];
    return lines.slice(-200).join("\n");
  }, [ocrJob, queryJob]);

  return (
    <main className="wrap">
      <div className="header">
        <h1>Regulation Compliance Dashboard</h1>
        <p>Run OCR extraction, run embedding queries, monitor progress, and review findings.</p>
      </div>

      <div className="grid">
        <section className="card">
          <h3>1. OCR Extraction</h3>
          <div className="row">
            <button onClick={startOCR} disabled={busy || ocrJob?.status === "running"}>
              Run OCR Extraction
            </button>
            <span>{ocrJob?.status || "idle"}</span>
          </div>
          <p>{ocrJob?.message || "No OCR job started."}</p>
          <div className="progress">
            <div className="progressFill" style={{ width: `${ocrJob?.progress || 0}%` }} />
          </div>
        </section>

        <section className="card">
          <h3>2. Embedding + Regulation Query</h3>
          <div className="row">
            <button onClick={startQuery} disabled={busy || queryJob?.status === "running"}>
              Run Embedding Queries
            </button>
            <span>{queryJob?.status || "idle"}</span>
          </div>
          <p>{queryJob?.message || "No query job started."}</p>
          <div className="progress">
            <div className="progressFill" style={{ width: `${queryJob?.progress || 0}%` }} />
          </div>
        </section>
      </div>

      <section className="card" style={{ marginTop: 16 }}>
        <h3>User Updates / Logs</h3>
        <div className="logs">{mergedLogs || "No logs yet."}</div>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h3>Embedding Report</h3>
        <table className="reportTable">
          <thead>
            <tr>
              <th>SoP Statement</th>
              <th>Breaking Regulation</th>
              <th>Why</th>
              <th>Evidence</th>
            </tr>
          </thead>
          <tbody>
            {findings.map((finding, idx) => (
              <tr key={idx}>
                <td>{finding.statement}</td>
                <td>
                  {finding.is_breaking_regulation ? (
                    <span className="badgeBad">YES</span>
                  ) : (
                    <span className="badgeOk">NO</span>
                  )}
                </td>
                <td>{finding.why}</td>
                <td>
                  {finding.evidence.slice(0, 5).map((ev, evIdx) => (
                    <div key={evIdx}>
                      {ev.document_name} p.{ev.page_number} ({ev.method}, score {ev.score?.toFixed?.(3) ?? ev.score})
                    </div>
                  ))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </main>
  );
}
