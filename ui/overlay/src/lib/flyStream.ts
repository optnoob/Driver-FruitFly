/**
 * Live stream client for the Python sim worker.
 *
 * Emits the template's own `ActivityFrame` from src/lib/replay.ts, so
 * `BrainScene` consumes live frames with no change at all:
 *
 *     type ActivityFrame = { time: number; values: [number, number][] }
 *
 * One module-level socket, shared by every subscriber via
 * `useSyncExternalStore` — several panels call `useFlyStream()`, and each one
 * opening its own connection would multiply the worker's JPEG encoding work
 * for identical data.
 *
 * Hard rule, inherited from the template: when nothing is connected, `frame`
 * is `null`. We never synthesise activity to fill a gap.
 */

import { useSyncExternalStore } from 'react'
import type { ActivityFrame } from './replay'

const DEFAULT_URL = 'ws://127.0.0.1:8766'
const RECONNECT_MS = [500, 1000, 2000, 4000, 8000] as const

export interface Telemetry {
  rate_steer_left_hz: number
  rate_steer_right_hz: number
  rate_throttle_hz: number
  throttle: number
  steering: number
  speed: number
  envReward: number
  crashed: boolean
  aversiveActive: boolean
  collisions: number
  episodes: number
  actions: number
  realtimeFactor: number
  msPerStep: number
}

export interface Provenance {
  nNeurons: number
  nEdges: number
  environment: string
  stepsPerAction: number
  invented: Record<string, unknown>
}

/** What the worker sends: a template ActivityFrame plus our extras. */
export interface FlyFrame extends ActivityFrame {
  /** Absolute peak rate in Hz that a value of 1.0 corresponds to. */
  peakRateHz: number
  /** Total cells that fired, which may exceed `values.length` (top-K). */
  activeCells: number
  windowMs: number
  telemetry: Telemetry
  provenance: Provenance
  /** base64 JPEG of the HighwayEnv render, or null. */
  envFrame: string | null
}

export type Status = 'connecting' | 'live' | 'disconnected'

export interface FlyStream {
  frame: FlyFrame | null
  status: Status
  /** Frames dropped by the validator (malformed or out of order). */
  rejected: number
}

function isValidFrame(x: unknown): x is FlyFrame {
  if (typeof x !== 'object' || x === null) return false
  const f = x as Partial<FlyFrame>
  if (typeof f.time !== 'number' || !Number.isFinite(f.time)) return false
  if (!Array.isArray(f.values)) return false
  // Same shape the template's parseReplay enforces: [id, value] pairs with a
  // normalised value. Checked here so a malformed frame is dropped rather than
  // quietly rendered as a blank brain.
  return f.values.every(
    (pair) =>
      Array.isArray(pair) &&
      pair.length === 2 &&
      Number.isSafeInteger(pair[0]) &&
      typeof pair[1] === 'number' &&
      Number.isFinite(pair[1]) &&
      pair[1] >= 0 &&
      pair[1] <= 1,
  )
}

// --- shared store ---------------------------------------------------------

const listeners = new Set<() => void>()

// Replaced wholesale on every change, so the reference identity that
// useSyncExternalStore compares is stable between notifications.
let snapshot: FlyStream = { frame: null, status: 'connecting', rejected: 0 }

let socket: WebSocket | null = null
let retryTimer: ReturnType<typeof setTimeout> | undefined
let attempt = 0
let lastTime = -Infinity
let url = DEFAULT_URL

function publish(next: Partial<FlyStream>): void {
  snapshot = { ...snapshot, ...next }
  listeners.forEach((l) => l())
}

function connect(): void {
  socket = new WebSocket(url)

  socket.onopen = () => {
    attempt = 0
    // A fresh connection may join a run already in progress, so the
    // monotonic-time check restarts here rather than rejecting every frame
    // until the next kernel reset.
    lastTime = -Infinity
    publish({ status: 'live' })
  }

  socket.onmessage = (ev) => {
    let parsed: unknown
    try {
      parsed = JSON.parse(ev.data as string)
    } catch {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    if (!isValidFrame(parsed)) {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    // Same contract as the template's validator: times must strictly advance.
    if (parsed.time <= lastTime) {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    lastTime = parsed.time
    publish({ frame: parsed })
  }

  socket.onclose = () => {
    socket = null
    publish({ status: 'disconnected' })
    if (listeners.size === 0) return // nobody is watching; stop retrying
    const delay = RECONNECT_MS[Math.min(attempt, RECONNECT_MS.length - 1)]
    attempt += 1
    retryTimer = setTimeout(connect, delay)
  }

  // onerror always precedes onclose, which already handles the retry.
  socket.onerror = () => socket?.close()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  if (!socket && !retryTimer) {
    publish({ status: 'connecting' })
    connect()
  }
  return () => {
    listeners.delete(listener)
    // Tear down only when the last panel unmounts, so navigating between
    // views does not drop and re-open the socket.
    if (listeners.size === 0) {
      clearTimeout(retryTimer)
      retryTimer = undefined
      attempt = 0
      socket?.close()
      socket = null
    }
  }
}

const getSnapshot = (): FlyStream => snapshot

/** Subscribe to the shared live stream. Safe to call from any component. */
export function useFlyStream(): FlyStream {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot)
}

/** Point the stream at a different worker. Call before the first render. */
export function configureFlyStream(nextUrl: string): void {
  url = nextUrl
}

/**
 * Drop body IDs the atlas does not draw.
 *
 * The graph has 166,700 neurons but the bundled atlas draws 124,289 somata
 * (optic, central and descending only). BrainScene looks up by ID, so unknown
 * IDs would silently do nothing; filtering makes the loss countable instead.
 */
export function restrictToAtlas(
  frame: FlyFrame | null,
  visibleIds: ReadonlySet<number>,
): { frame: ActivityFrame | null; dropped: number } {
  if (!frame) return { frame: null, dropped: 0 }
  const values = frame.values.filter(([id]) => visibleIds.has(id))
  return {
    frame: { time: frame.time, values },
    dropped: frame.values.length - values.length,
  }
}
