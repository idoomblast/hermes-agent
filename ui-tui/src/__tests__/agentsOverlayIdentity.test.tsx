import { PassThrough } from 'node:stream'

import { Box, renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, expect, it, vi } from 'vitest'

import { applyAgentSnapshot } from '../app/agentRoster.js'
import { $spawnHistory, clearSpawnHistory } from '../app/spawnHistoryStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { AgentsOverlay } from '../components/agentsOverlay.js'
import type { GatewayClient } from '../gatewayClient.js'
import { DEFAULT_THEME } from '../theme.js'
import type { SubagentProgress } from '../types.js'

const delay = (ms: number) => new Promise(r => setTimeout(r, ms))

const snapRow = (id: string, goal: string) => ({
  depth: 0,
  goal,
  status: 'running',
  subagent_id: id,
  tool_count: 1,
  tools: ['terminal']
})

const progress = (id: string, goal: string): SubagentProgress => ({
  depth: 0,
  goal,
  id,
  index: 0,
  notes: [],
  parentId: null,
  status: 'running',
  taskCount: 1,
  thinking: [],
  toolCount: 1,
  tools: ['terminal']
})

function mountOverlay(request: ReturnType<typeof vi.fn>) {
  const stdout = Object.assign(new PassThrough(), { columns: 80, rows: 24, isTTY: false })
  const stdin = Object.assign(new PassThrough(), {
    columns: 80,
    rows: 24,
    isTTY: true,
    setRawMode: () => {},
    ref: () => {},
    unref: () => {}
  })
  const state = { output: '' }
  stdout.on('data', chunk => {
    state.output += stripAnsi(chunk.toString())
  })
  const view = renderSync(
    <Box height={22} width={80}>
      <AgentsOverlay gw={{ request } as unknown as GatewayClient} onClose={() => {}} t={DEFAULT_THEME} />
    </Box>,
    {
      stdout: stdout as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stderr: new PassThrough() as unknown as NodeJS.WriteStream,
      patchConsole: false
    }
  )
  return {
    clear: () => {
      state.output = ''
    },
    get output() {
      return state.output
    },
    stdin,
    view
  }
}

afterEach(() => {
  clearSpawnHistory()
  applyAgentSnapshot(null)
  resetUiState()
})

it('keeps the opened agent pinned by identity when a refresh drops it for a sibling', async () => {
  patchUiState({ sid: 'owner' })
  const request = vi.fn(async () => ({}))
  applyAgentSnapshot('owner', {
    subagents: [snapRow('alpha', 'alpha-goal'), snapRow('beta', 'beta-goal')],
    delegations: []
  })
  const mounted = mountOverlay(request)
  try {
    await delay(120)
    mounted.stdin.write('d')
    await vi.waitFor(() => expect(mounted.output).toContain('alpha-goal'), { timeout: 3000 })

    mounted.clear()
    // Refresh: alpha disappears from the live roster and beta now occupies its
    // row. The open detail (and its controls) must stay on alpha.
    applyAgentSnapshot('owner', { subagents: [snapRow('beta', 'beta-goal')], delegations: [] })
    await delay(300)

    expect(mounted.output).toContain('alpha-goal')
    expect(mounted.output).not.toContain('beta-goal')

    mounted.stdin.write('x')
    await vi.waitFor(
      () => expect(request).toHaveBeenCalledWith('subagent.interrupt', { session_id: 'owner', subagent_id: 'alpha' }),
      { timeout: 3000 }
    )
  } finally {
    mounted.view.unmount()
    mounted.view.cleanup()
  }
})

it('does not flip to the archived replay during the grace after the live roster empties', async () => {
  patchUiState({ sid: 'owner' })
  $spawnHistory.set([
    {
      finishedAt: 2,
      id: 'snap-1',
      label: 'previous',
      sessionId: 'owner',
      startedAt: 1,
      subagents: [progress('archived', 'archived-goal')]
    }
  ])
  applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
  const mounted = mountOverlay(vi.fn(async () => ({})))
  try {
    await delay(120)
    mounted.clear()
    applyAgentSnapshot('owner', { subagents: [], delegations: [] })
    await delay(300)

    expect(mounted.output).not.toContain('archived-goal')

    await vi.waitFor(() => expect(mounted.output).toContain('archived-goal'), { timeout: 4000 })
  } finally {
    mounted.view.unmount()
    mounted.view.cleanup()
  }
})

it('clears the replay grace when the live roster recovers before the timer fires', async () => {
  patchUiState({ sid: 'owner' })
  $spawnHistory.set([
    {
      finishedAt: 2,
      id: 'snap-1',
      label: 'previous',
      sessionId: 'owner',
      startedAt: 1,
      subagents: [progress('archived', 'archived-goal')]
    }
  ])
  applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
  const mounted = mountOverlay(vi.fn(async () => ({})))
  try {
    await delay(120)
    mounted.clear()
    // Transient empty: the grace window opens.
    applyAgentSnapshot('owner', { subagents: [], delegations: [] })
    await delay(200)
    expect(mounted.output).not.toContain('archived-goal')

    // Roster recovers BEFORE the 2.5s timer. Its timer is cancelled, so the
    // grace flag must be cleared with it instead of staying stale.
    applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
    await delay(200)

    // Move to the archived turn, empty the roster there (a run where the
    // grace must not re-arm), then step back to the live list: with a stale
    // flag the archived fallback would stay suppressed with no timer alive.
    mounted.stdin.write('<')
    await delay(150)
    applyAgentSnapshot('owner', { subagents: [], delegations: [] })
    await delay(150)
    mounted.clear()
    mounted.stdin.write('>')
    await vi.waitFor(() => expect(mounted.output).toContain('archived-goal'), { timeout: 1200 })
  } finally {
    mounted.view.unmount()
    mounted.view.cleanup()
  }
})

it('closes a steer pane (and its draft) when the owner session changes', async () => {
  patchUiState({ sid: 'owner' })
  const request = vi.fn(async () => ({}))
  applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
  const mounted = mountOverlay(request)
  try {
    await delay(120)
    mounted.stdin.write('e')
    await vi.waitFor(() => expect(mounted.output).toContain('Steer alpha'), { timeout: 3000 })
    mounted.stdin.write('draft-for-alpha')
    await vi.waitFor(() => expect(mounted.output).toContain('draft-for-alpha'), { timeout: 3000 })

    mounted.clear()
    // Session switch: the new owner has its own live subagent. The pane, its
    // pin and the draft must not survive into the new owner.
    applyAgentSnapshot('owner', { subagents: [], delegations: [] })
    applyAgentSnapshot('other', { subagents: [snapRow('gamma', 'gamma-goal')], delegations: [] })
    patchUiState({ sid: 'other' })
    await delay(300)

    expect(mounted.output).not.toContain('Steer alpha')
    expect(mounted.output).not.toContain('draft-for-alpha')
    expect(mounted.output).toContain('gamma-goal')

    // Returning to the original owner must not resurrect the closed pane or its
    // draft. This runs BEFORE any keypress: a fresh `e` would overwrite the pin
    // and hide a pane that only the owner-change teardown actually closes.
    mounted.clear()
    applyAgentSnapshot('other', { subagents: [], delegations: [] })
    applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
    patchUiState({ sid: 'owner' })
    await delay(300)
    expect(mounted.output).toContain('alpha-goal')
    expect(mounted.output).not.toContain('Steer alpha')
    expect(mounted.output).not.toContain('draft-for-alpha')

    // An immediate steer keypress on the new owner opens its own row's pane only.
    applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
    applyAgentSnapshot('other', { subagents: [snapRow('gamma', 'gamma-goal')], delegations: [] })
    patchUiState({ sid: 'other' })
    await delay(300)
    mounted.clear()
    mounted.stdin.write('e')
    await vi.waitFor(() => expect(mounted.output).toContain('Steer gamma'), { timeout: 3000 })
    expect(mounted.output).not.toContain('Steer alpha')
    expect(request).not.toHaveBeenCalledWith('subagent.steer', expect.objectContaining({ subagent_id: 'alpha' }))
  } finally {
    mounted.view.unmount()
    mounted.view.cleanup()
  }
})

it('cancels a pending replay-grace timer when the owner session changes', async () => {
  patchUiState({ sid: 'owner' })
  $spawnHistory.set([
    {
      finishedAt: 2,
      id: 'snap-1',
      label: 'previous',
      sessionId: 'owner',
      startedAt: 1,
      subagents: [progress('archived', 'archived-goal')]
    }
  ])
  applyAgentSnapshot('owner', { subagents: [snapRow('alpha', 'alpha-goal')], delegations: [] })
  const mounted = mountOverlay(vi.fn(async () => ({})))
  try {
    await delay(120)
    mounted.clear()
    // Live roster empties: the 2.5s grace timer is armed.
    applyAgentSnapshot('owner', { subagents: [], delegations: [] })
    await delay(200)
    expect(mounted.output).not.toContain('archived-goal')

    // The owner switches while the timer is pending. Roster length, history
    // index and mode are identical, so without sid in the effect deps the old
    // timer survives and fires into the new owner's view.
    applyAgentSnapshot('other', { subagents: [], delegations: [] })
    patchUiState({ sid: 'other' })
    await delay(2700)

    // The new owner legitimately sees its own archived replay (no live roster),
    // but the old owner's pending timer must not fire a "turn finished" flash
    // or advance historyIndex in this view.
    expect(mounted.output).not.toContain('turn finished')
  } finally {
    mounted.view.unmount()
    mounted.view.cleanup()
  }
})
