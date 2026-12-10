import "leaflet/dist/leaflet.css"
import { useEffect, useMemo, useRef, useState } from "react"
import type { Map as LeafletMap, GeoJSON as LeafletGeoJSON } from "leaflet"
import { formatDuration, type Run, type SampleResult } from "../../lib/types"
import { useResults } from "../../islands/useResults"
import DiffViewer from "../../islands/DiffViewer"

const GEOJSON_SCORE = "closures_geojson"
const SIMILARITY_SCORE = "geojson_similarity"
const BLOCKED_SCORE = "blocked_requests"
const THUMB_SCORE = "closures_thumbnail"
const CLOSED_COLOR = "#c0392b"

interface Entry {
  key: string
  run: Run
  sample: SampleResult
  geojson: any | null
  similarity: number | null
}

function similarityScore(sample: SampleResult): number | null {
  const v = sample.scores[SIMILARITY_SCORE]?.value
  return typeof v === "number" ? v : null
}

function parseGeoJSON(sample: SampleResult) {
  const raw = sample.scores[GEOJSON_SCORE]?.explanation
  if (!raw) return null
  try {
    const data = JSON.parse(raw)
    return data?.type === "FeatureCollection" ? data : null
  } catch {
    return null
  }
}

function ClosuresMap({ geojson }: { geojson: any | null }) {
  const el = useRef<HTMLDivElement>(null)
  const map = useRef<LeafletMap | null>(null)
  const layer = useRef<LeafletGeoJSON | null>(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    let cancelled = false
    import("leaflet").then((L) => {
      if (cancelled || !el.current || map.current) return
      map.current = L.map(el.current, { scrollWheelZoom: false }).setView(
        [38.8895, -77.0353],
        14,
      )
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "© OpenStreetMap contributors",
      }).addTo(map.current)
      setReady(true)
    })
    return () => {
      cancelled = true
      map.current?.remove()
      map.current = null
    }
  }, [])

  useEffect(() => {
    if (!ready || !map.current) return
    let cancelled = false
    import("leaflet").then((L) => {
      if (cancelled || !map.current) return
      layer.current?.remove()
      layer.current = null
      if (!geojson) return
      const style = () => ({ color: CLOSED_COLOR, weight: 5, opacity: 0.8 })
      layer.current = L.geoJSON(geojson, {
        style,
        pointToLayer: (_f, latlng) =>
          L.circleMarker(latlng, { ...style(), radius: 6 }),
        onEachFeature: (f, l) => {
          const p = f.properties ?? {}
          l.bindTooltip(
            [p.name, p.hours].filter(Boolean).join(" · ") || "Closure",
            { sticky: true },
          )
        },
      }).addTo(map.current)
      const bounds = layer.current.getBounds()
      if (bounds.isValid()) map.current.fitBounds(bounds, { padding: [20, 20] })
    })
    return () => {
      cancelled = true
    }
  }, [ready, geojson])

  return <div ref={el} className="closures-map" />
}

function useColumnCount() {
  const [narrow, setNarrow] = useState(false)
  useEffect(() => {
    const mq = window.matchMedia("(max-width: 640px)")
    const update = () => setNarrow(mq.matches)
    update()
    mq.addEventListener("change", update)
    return () => mq.removeEventListener("change", update)
  }, [])
  return narrow ? 3 : 5
}

function EntryRow({ entry }: { entry: Entry }) {
  const thumb = entry.sample.scores[THUMB_SCORE]?.explanation
  const columns = useColumnCount()
  const [open, setOpen] = useState(false)
  const [showDiff, setShowDiff] = useState(false)
  const { run, sample, geojson } = entry
  const explanation = sample.scores[SIMILARITY_SCORE]?.explanation ?? ""
  const hasBlocked = BLOCKED_SCORE in sample.scores
  const blocked = sample.scores[BLOCKED_SCORE]?.explanation ?? ""

  return (
    <>
      <tr className="results-toggle-row" onClick={() => setOpen(!open)}>
        <td className="cell-truncate">
          <span className="row-caret">{open ? "▾" : "▸"}</span>
          {run.provider_id}
          <span className="closures-harness-inline">{run.solver}</span>
        </td>
        <td className="cell-truncate closures-col-harness">{run.solver || "unknown harness"}</td>
        <td style={{ textAlign: "center" }}>
          {thumb && (
            <img className="closures-thumb" src={thumb} alt="" width={160} height={112} />
          )}
        </td>
        <td className="num">
          {entry.similarity === null ? (
            "–"
          ) : (
            <span className="badge badge-none">
              {Math.round(entry.similarity * 100)}%
            </span>
          )}
        </td>
        <td className="num closures-col-duration">{formatDuration(sample.duration_ms)}</td>
      </tr>
      {open && (
        <tr className="results-detail-row">
          <td colSpan={columns}>
            <div className="results-detail-body">
              <ClosuresMap geojson={geojson} />
              {!geojson && (
                <p className="closures-legend">
                  No valid GeoJSON produced by this run
                </p>
              )}
              {explanation && <p>{explanation}</p>}
              {hasBlocked && (
                <p className="closures-legend">
                  <strong>Blocked requests:</strong>{" "}
                  {blocked ? blocked.split("\n").join(", ") : "none"}
                </p>
              )}
              <p>
                <button
                  className="closures-pick"
                  onClick={() => setShowDiff(!showDiff)}
                >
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

export default function StreetClosuresResults({
  url,
}: {
  url: string
}) {
  const { data, error } = useResults(url)

  const entries = useMemo<Entry[]>(() => {
    if (!data) return []
    const out: Entry[] = []
    for (const run of data.runs) {
      for (const sample of run.samples) {
        out.push({
          key: `${run.provider_id}|${run.solver}|${sample.id}`,
          run,
          sample,
          geojson: parseGeoJSON(sample),
          similarity: similarityScore(sample),
        })
      }
    }
    return out.sort((a, b) => {
      const ja = a.similarity ?? -1
      const jb = b.similarity ?? -1
      if (jb !== ja) return jb - ja
      return (
        (a.sample.duration_ms ?? Infinity) - (b.sample.duration_ms ?? Infinity)
      )
    })
  }, [data])

  if (error) return <p>Failed to load results: {error}</p>
  if (!data) return <p>Loading results…</p>
  if (!entries.length) return <p>No runs yet.</p>

  return (
    <table className="leaderboard results-table">
      <colgroup>
        <col style={{ width: "30%" }} />
        <col className="closures-col-harness" style={{ width: "18%" }} />
        <col style={{ width: "22%" }} />
        <col style={{ width: "15%" }} />
        <col className="closures-col-duration" style={{ width: "15%" }} />
      </colgroup>
      <thead>
        <tr>
          <th>Model</th>
          <th className="closures-col-harness">Harness</th>
          <th style={{ textAlign: "center" }}>Map</th>
          <th className="num">Accuracy (F1)</th>
          <th className="num closures-col-duration">Duration</th>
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
