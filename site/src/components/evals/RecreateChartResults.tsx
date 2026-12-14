import { useMemo, useState } from "react"
import { formatDuration, type Run, type SampleResult } from "../../lib/types"
import { useResults } from "../../islands/useResults"
import DiffViewer from "../../islands/DiffViewer"

const PAGE_SCORE = "chart_page"
const WIDTH = 698
const HEIGHT = 276

interface Entry {
  key: string
  run: Run
  sample: SampleResult
  html: string | null
  scored: boolean
}

function EntryRow({ entry }: { entry: Entry }) {
  const [open, setOpen] = useState(false)
  const [showDiff, setShowDiff] = useState(false)
  const { run, sample, html } = entry

  return (
    <>
      <tr className="results-toggle-row" onClick={() => setOpen(!open)}>
        <td className="cell-truncate">
          <span className="row-caret">{open ? "▾" : "▸"}</span>
          {run.provider_id}
        </td>
        <td className="cell-truncate">{run.solver || "unknown harness"}</td>
        <td style={{ textAlign: "center" }}>
          {html?.startsWith("data:image/") ? (
            <img src={html} width={220} alt="" style={{ display: "block", margin: "0 auto" }} />
          ) : (
            "–"
          )}
        </td>
        <td className="num">{formatDuration(sample.duration_ms)}</td>
      </tr>
      {open && (
        <tr className="results-detail-row">
          <td colSpan={4}>
            <div className="results-detail-body">
              <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem" }}>
                <figure style={{ margin: 0 }}>
                  {html?.startsWith("data:image/") ? (
                    <img
                      src={html}
                      width={WIDTH}
                      height={HEIGHT}
                      alt={`${run.provider_id} chart`}
                      style={{ border: "1px solid #ddd" }}
                    />
                  ) : html ? (
                    <iframe
                      title={`${run.provider_id} chart`}
                      srcDoc={html}
                      sandbox="allow-scripts"
                      width={WIDTH}
                      height={HEIGHT}
                      style={{ border: "1px solid #ddd" }}
                    />
                  ) : (
                    <p>
                      {entry.scored
                        ? "This project couldn't be rendered."
                        : "No page was captured for this run. Re-run the eval."}
                    </p>
                  )}
                </figure>
              </div>
              <p>
                <button onClick={() => setShowDiff(!showDiff)}>
                  {showDiff ? "Hide" : "Show"} diff
                </button>
              </p>
              {showDiff && <DiffViewer diff={sample.diff ?? ""} />}
            </div>
          </td>
        </tr>
      )}
    </>
  )
}

export default function RecreateChartResults({ url }: { url: string }) {
  const { data, error } = useResults(url)

  const entries = useMemo<Entry[]>(() => {
    if (!data) return []
    return data.runs
      .flatMap((run) =>
        run.samples.map((sample) => ({
          key: `${run.provider_id}|${run.solver}|${sample.id}`,
          run,
          sample,
          html: sample.scores[PAGE_SCORE]?.explanation || null,
          scored: PAGE_SCORE in sample.scores,
        })),
      )
      .sort(
        (a, b) =>
          (a.sample.duration_ms ?? Infinity) - (b.sample.duration_ms ?? Infinity),
      )
  }, [data])

  if (error) return <p>Failed to load results: {error}</p>
  if (!data) return <p>Loading results…</p>
  if (!entries.length) return <p>No runs yet.</p>

  return (
    <table className="leaderboard results-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Harness</th>
          <th style={{ textAlign: "center" }}>Chart</th>
          <th className="num">Duration</th>
        </tr>
      </thead>
      <tbody>
        {entries.map((e) => (
          <EntryRow key={e.key} entry={e} />
        ))}
      </tbody>
    </table>
  )
}
