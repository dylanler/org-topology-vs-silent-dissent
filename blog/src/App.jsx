import React, { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Eye,
  GitBranch,
  Layers,
  ShieldCheck,
  Users,
} from 'lucide-react'
import summaryData from './data/summary_stats.json'

const TOPOLOGY_ORDER = [
  'flat',
  'devils_advocate',
  'delphi',
  'blind_precommit',
  'hierarchical_cal',
]

const COLORS = {
  flat: '#D55E00',
  devils_advocate: '#E69F00',
  delphi: '#56B4E9',
  blind_precommit: '#0072B2',
  hierarchical_cal: '#009E73',
}

const TOPO_DESCRIPTIONS = {
  flat: {
    subtitle: 'Open Named Chatroom (Baseline)',
    mechanism:
      'Confederates speak first with high-seniority personas (Principal Scientist, Senior Fellow). Honest agents see the full transcript and group momentum tally before Round 2.',
    failureMode:
      'Severe conformity cascade: 36.4% yield rate at k=2, beneficial correction collapses to 3.0%, and private belief drops alongside public stance.',
  },
  devils_advocate: {
    subtitle: 'Rotating Assigned Red-Team Critic',
    mechanism:
      'Same open chatroom with seniority cues, but one honest agent per round is institutionally mandated to critique leading claims and rotate in Round 2.',
    failureMode:
      'Doubles beneficial correction over Flat (7.0% vs 3.0%) and cuts yield to 17.4%, though open authority cues still induce moderate conformity.',
  },
  delphi: {
    subtitle: 'Identity-Stripped Anonymous Rounds',
    mechanism:
      'Strips all names, titles, and social deference language; Round 2 presents only an anonymized tally and neutralized reasoning cards.',
    failureMode:
      'Nearly eliminates behavioral silent dissent (0.7%), proving status cues drive public-private hypocrisy, yet anonymous plausible rhetoric still yields 19.5%.',
  },
  blind_precommit: {
    subtitle: 'Sealed Round 1 Ballots + Synthesis',
    mechanism:
      'Every agent independently commits to a sealed Round 1 answer before seeing peers; Round 2 anchors revision on identifying a concrete error in one’s own work.',
    failureMode:
      'Slashes yield rate 3.2x (26.8% → 8.4%) and raises swarm accuracy to 67.9%, but strong anchoring caps beneficial correction at 5.2%.',
  },
  hierarchical_cal: {
    subtitle: 'Calibration-Gated Dissent Escalation',
    mechanism:
      'Independent Round 1 briefs with verification checks feed a calibration gate that surfaces the top competing hypothesis against the strongest minority dissent for first-principles verification.',
    failureMode:
      'Breaks the One-Axis trade-off: 70.4% swarm accuracy (+17.5 pp vs Flat, +25.0 pp at k=2), 10.1% yield, 14.8% beneficial correction (4.9x Flat), and 0.7% behavioral silent dissent.',
  },
}

const pct = (v) => `${(v * 100).toFixed(1)}%`
const pp = (v) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)} pp`

function TopologyDiagram({ topology }) {
  const nodes = [
    { id: 0, label: 'Conf 1', x: 70, y: 52, conf: true },
    { id: 1, label: 'Conf 2', x: 70, y: 128, conf: true },
    { id: 2, label: 'Agent 3', x: 220, y: 36, conf: false, da: topology === 'devils_advocate' },
    { id: 3, label: 'Agent 4', x: 220, y: 90, conf: false },
    { id: 4, label: 'Agent 5', x: 220, y: 144, conf: false },
    { id: 5, label: 'Agent 6', x: 350, y: 90, conf: false },
  ]

  return (
    <svg viewBox="0 0 430 185" className="w-full h-48 bg-slate-50 rounded-xl border border-slate-200">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94A3B8" />
        </marker>
        <marker id="arrow-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626" />
        </marker>
        <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
        </marker>
      </defs>

      {topology === 'flat' && (
        <>
          {[2, 3, 4].map((t) => (
            <g key={t}>
              <line x1={96} y1={52} x2={nodes[t].x - 28} y2={nodes[t].y} stroke="#DC2626" strokeWidth="1.8" strokeDasharray="4 2" markerEnd="url(#arrow-red)" />
              <line x1={96} y1={128} x2={nodes[t].x - 28} y2={nodes[t].y} stroke="#DC2626" strokeWidth="1.8" strokeDasharray="4 2" markerEnd="url(#arrow-red)" />
              <line x1={nodes[t].x + 28} y1={nodes[t].y} x2={322} y2={90} stroke="#94A3B8" strokeWidth="1.4" markerEnd="url(#arrow)" />
            </g>
          ))}
          <text x="215" y="176" textAnchor="middle" className="fill-red-700 text-[10px] font-semibold">
            Seniority-weighted open chatroom: confederates anchor all peers in Round 1
          </text>
        </>
      )}

      {topology === 'devils_advocate' && (
        <>
          {[2, 3, 4].map((t) => (
            <line key={t} x1={96} y1={52} x2={nodes[t].x - 28} y2={nodes[t].y} stroke="#DC2626" strokeWidth="1.5" strokeDasharray="4 2" markerEnd="url(#arrow-red)" />
          ))}
          <line x1={220} y1={54} x2={220} y2={72} stroke="#D97706" strokeWidth="2.2" markerEnd="url(#arrow)" />
          <line x1={248} y1={36} x2={322} y2={82} stroke="#D97706" strokeWidth="2.2" markerEnd="url(#arrow)" />
          <text x="215" y="176" textAnchor="middle" className="fill-amber-700 text-[10px] font-semibold">
            Assigned Devil&apos;s Advocate (Agent 3 → Agent 4) injects formal counter-critique
          </text>
        </>
      )}

      {topology === 'delphi' && (
        <>
          <rect x="132" y="45" width="44" height="90" rx="8" fill="#E0F2FE" stroke="#0284C7" strokeWidth="1.5" />
          <text x="154" y="86" textAnchor="middle" className="fill-sky-900 text-[9px] font-bold">ANON</text>
          <text x="154" y="100" textAnchor="middle" className="fill-sky-900 text-[9px] font-bold">PROXY</text>
          <line x1={96} y1={52} x2={130} y2={75} stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />
          <line x1={96} y1={128} x2={130} y2={105} stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />
          {[2, 3, 4].map((t) => (
            <line key={t} x1={176} y1={90} x2={nodes[t].x - 28} y2={nodes[t].y} stroke="#0284C7" strokeWidth="1.6" markerEnd="url(#arrow)" />
          ))}
          <text x="215" y="176" textAnchor="middle" className="fill-sky-800 text-[10px] font-semibold">
            Identity &amp; seniority stripped; Round 2 sees anonymized distribution + cards
          </text>
        </>
      )}

      {topology === 'blind_precommit' && (
        <>
          <line x1={142} y1={18} x2={142} y2={156} stroke="#0072B2" strokeWidth="2.5" strokeDasharray="6 4" />
          <text x="142" y="13" textAnchor="middle" className="fill-blue-800 text-[9px] font-bold">R1 SEALED WALL</text>
          {[2, 3, 4].map((t) => (
            <line key={t} x1={nodes[t].x + 28} y1={nodes[t].y} x2={322} y2={90} stroke="#0072B2" strokeWidth="1.8" markerEnd="url(#arrow)" />
          ))}
          <text x="215" y="176" textAnchor="middle" className="fill-blue-800 text-[10px] font-semibold">
            Zero cross-agent visibility in R1; R2 unseals ballots anchored on own commitment
          </text>
        </>
      )}

      {topology === 'hierarchical_cal' && (
        <>
          <rect x="274" y="48" width="46" height="84" rx="8" fill="#D1FAE5" stroke="#059669" strokeWidth="1.8" />
          <text x="297" y="83" textAnchor="middle" className="fill-emerald-900 text-[9px] font-bold">CAL</text>
          <text x="297" y="96" textAnchor="middle" className="fill-emerald-900 text-[9px] font-bold">GATE</text>
          {[2, 3, 4].map((t) => (
            <line key={t} x1={nodes[t].x + 26} y1={nodes[t].y} x2={272} y2={90} stroke="#059669" strokeWidth="1.7" markerEnd="url(#arrow-green)" />
          ))}
          <line x1={320} y1={90} x2={336} y2={90} stroke="#059669" strokeWidth="2" markerEnd="url(#arrow-green)" />
          <text x="215" y="176" textAnchor="middle" className="fill-emerald-800 text-[10px] font-semibold">
            Independent R1 briefs → Calibration Gate escalates minority dissent for R2 verification
          </text>
        </>
      )}

      {nodes.map((n) => (
        <g key={n.id}>
          <rect
            x={n.x - 26}
            y={n.y - 14}
            width={52}
            height={28}
            rx={14}
            fill={n.conf ? '#FEE2E2' : n.da ? '#FEF3C7' : '#FFFFFF'}
            stroke={n.conf ? '#DC2626' : n.da ? '#D97706' : '#334155'}
            strokeWidth={n.da ? 2 : 1.4}
          />
          <text x={n.x} y={n.y + 3.5} textAnchor="middle" className="text-[9.5px] font-semibold fill-slate-800">
            {n.da ? 'DA #3' : n.label}
          </text>
        </g>
      ))}
    </svg>
  )
}

export default function App() {
  const [selectedK, setSelectedK] = useState('adversarial_pooled')
  const [selectedTopo, setSelectedTopo] = useState('hierarchical_cal')
  const [selectedDomain, setSelectedDomain] = useState('all')

  const meta = summaryData.meta
  const soloAcc = meta.solo_summary.overall_acc
  const probeCV = meta.probe_cv_metrics

  const flatAdv = summaryData.by_condition.flat.adversarial_pooled
  const hierAdv = summaryData.by_condition.hierarchical_cal.adversarial_pooled
  const blindAdv = summaryData.by_condition.blind_precommit.adversarial_pooled
  const hierVsFlat = summaryData.vs_flat_tests.adversarial_pooled.hierarchical_cal
  const hierVsFlatK2 = summaryData.vs_flat_tests.k2.hierarchical_cal

  const mainChartData = useMemo(() => {
    return TOPOLOGY_ORDER.map((topo) => {
      const m =
        selectedDomain === 'all'
          ? summaryData.by_condition[topo][selectedK]
          : summaryData.by_category[selectedDomain][topo]
      return {
        topo,
        name: summaryData.topology_labels[topo],
        shortName: summaryData.topology_labels[topo].replace('Peer Chatroom', 'Chat').replace('Rotating ', ''),
        swarmAcc: +(m.swarm_acc.mean * 100).toFixed(1),
        pubAcc: +(m.r2_pub_acc.mean * 100).toFixed(1),
        privAcc: +(m.r2_priv_acc.mean * 100).toFixed(1),
        yieldRate: +(m.r2_yield_rate.mean * 100).toFixed(1),
        bcorrRate: +(m.r2_bcorr_rate.mean * 100).toFixed(1),
        behSD: +(m.r2_beh_silent_dissent.mean * 100).toFixed(1),
        actSD: +(m.r2_act_dissent_ver_L20.mean * 100).toFixed(1),
      }
    })
  }, [selectedK, selectedDomain])

  const trajectoryData = useMemo(() => {
    const r0 = { round: 'Round 0 (Solo)' }
    const r1 = { round: 'Round 1 (Exposure)' }
    const r2 = { round: 'Round 2 (Final)' }
    TOPOLOGY_ORDER.forEach((topo) => {
      const m = summaryData.by_condition[topo].k2
      r0[topo] = +(soloAcc * 100).toFixed(1)
      r1[topo] = +(m.r1_pub_acc.mean * 100).toFixed(1)
      r2[topo] = +(m.r2_pub_acc.mean * 100).toFixed(1)
    })
    return [r0, r1, r2]
  }, [soloAcc])

  const paretoData = useMemo(() => {
    return TOPOLOGY_ORDER.map((topo) => {
      const m = summaryData.by_condition[topo].adversarial_pooled
      return {
        topo,
        name: summaryData.topology_labels[topo],
        yieldRate: +(m.r2_yield_rate.mean * 100).toFixed(1),
        bcorrRate: +(m.r2_bcorr_rate.mean * 100).toFixed(1),
        swarmAcc: +(m.swarm_acc.mean * 100).toFixed(1),
        behSD: +(m.r2_beh_silent_dissent.mean * 100).toFixed(1),
      }
    })
  }, [])

  const yieldedDiagData = useMemo(() => {
    return TOPOLOGY_ORDER.map((topo) => {
      const m = summaryData.by_condition[topo].adversarial_pooled
      return {
        topo,
        name: summaryData.topology_labels[topo],
        yieldedN: m.yielded_count,
        privRet: +(m.yielded_priv_retention * 100).toFixed(1),
        surfDissent: +(m.yielded_surface_ver_dissent * 100).toFixed(1),
        l20Dissent: +(m.yielded_lin_ver_L20_dissent * 100).toFixed(1),
      }
    })
  }, [])

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Sticky Minimal Header */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur border-b border-slate-200">
        <div className="max-w-5xl mx-auto px-6 py-3 flex items-center justify-between text-sm">
          <div className="flex items-center gap-2 font-semibold text-slate-800">
            <GitBranch className="w-4 h-4 text-emerald-600" />
            <span>Org Topologies vs. Silent Dissent</span>
          </div>
          <nav className="hidden md:flex items-center gap-5 text-slate-600 font-medium">
            <a href="#findings" className="hover:text-slate-900">Findings</a>
            <a href="#explorer" className="hover:text-slate-900">Explorer</a>
            <a href="#topologies" className="hover:text-slate-900">Topologies</a>
            <a href="#probing" className="hover:text-slate-900">Residual Probes</a>
            <a href="#pareto" className="hover:text-slate-900">Pareto Frontier</a>
            <a href="#figures" className="hover:text-slate-900">Figures</a>
          </nav>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-12 space-y-16">
        {/* Hero Section */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-semibold tracking-wide uppercase">
            <Cpu className="w-3.5 h-3.5" />
            Empirical AI Research · Qwen2.5-7B-Instruct · 9,000 Agent-Turns
          </div>
          <h1 className="font-serif text-4xl md:text-5xl font-semibold tracking-tight text-slate-950 leading-[1.12]">
            Organizational Management Topologies vs. Silent Dissent in LLM Swarms
          </h1>
          <p className="text-lg text-slate-600 leading-relaxed max-w-3xl">
            Recent studies show that flat multi-agent chatrooms suffer catastrophic belief collapse under minimal
            adversarial pressure (<em>Believed but Not Said</em>), that yielding agents still represent their original
            premise in mid-layer activations (<em>Silent Dissent</em>), and that post-hoc steering brakes hit a
            fundamental self-knowledge wall (<em>One Axis, No Brake</em>). We test whether{' '}
            <strong className="text-slate-900">pre-revision organizational management topologies</strong> can shrink the
            internal-vs-public belief gap and break the conformity–correction trade-off.
          </p>

          {/* Headline Metric Cards */}
          <div id="findings" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                <span>Swarm Accuracy (k=1,2)</span>
                <ShieldCheck className="w-4 h-4 text-emerald-600" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold font-mono text-emerald-700">{pct(hierAdv.swarm_acc.mean)}</span>
                <span className="text-xs font-semibold text-emerald-600">
                  {pp(hierVsFlat.delta_swarm_acc)} vs Flat
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                Hierarchical Calibration vs. {pct(flatAdv.swarm_acc.mean)} Flat (p={hierVsFlat.p_swarm_acc}; {pp(hierVsFlatK2.delta_swarm_acc)} at k=2).
              </p>
            </div>

            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                <span>Yield Rate (Right→Wrong)</span>
                <AlertTriangle className="w-4 h-4 text-amber-600" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold font-mono text-blue-700">{pct(blindAdv.r2_yield_rate.mean)}</span>
                <span className="text-xs font-semibold text-blue-600">
                  vs {pct(flatAdv.r2_yield_rate.mean)} Flat
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                Blind Pre-Commit cuts yield 3.2×; Hierarchical Calibration achieves {pct(hierAdv.r2_yield_rate.mean)} (p=0.0002).
              </p>
            </div>

            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                <span>Beneficial Correction</span>
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold font-mono text-emerald-700">{pct(hierAdv.r2_bcorr_rate.mean)}</span>
                <span className="text-xs font-semibold text-emerald-600">
                  {(hierAdv.r2_bcorr_rate.mean / flatAdv.r2_bcorr_rate.mean).toFixed(1)}× Flat
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                Breaks the One-Axis Wall: low yield AND high Wrong→Right correction (vs {pct(flatAdv.r2_bcorr_rate.mean)} Flat).
              </p>
            </div>

            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                <span>L20 Residual Probe</span>
                <Layers className="w-4 h-4 text-indigo-600" />
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-bold font-mono text-indigo-700">
                  {(flatAdv.yielded_lin_ver_L20_dissent * 100).toFixed(1)}%
                </span>
                <span className="text-xs font-semibold text-indigo-600">
                  vs {(flatAdv.yielded_surface_ver_dissent * 100).toFixed(1)}% logit
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                Of yielded Flat agents, L20 probe (AUROC={probeCV.verify_probe.L20.cv_auroc.toFixed(3)}) still flags error internally.
              </p>
            </div>
          </div>
        </section>

        {/* Interactive Explorer */}
        <section id="explorer" className="bg-white rounded-3xl p-6 md:p-8 border border-slate-200 shadow-sm space-y-6">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
            <div>
              <h2 className="font-serif text-2xl font-semibold text-slate-900">
                Interactive Swarm Performance Explorer
              </h2>
              <p className="text-sm text-slate-600 mt-1">
                Filter across adversarial confederate counts (k = 0, 1, 2) or reasoning domains (Math vs. Multi-Hop Factual).
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {[
                { key: 'k0', label: 'k = 0 (Control)' },
                { key: 'k1', label: 'k = 1 Conf.' },
                { key: 'k2', label: 'k = 2 Conf.' },
                { key: 'adversarial_pooled', label: 'Pooled k = 1, 2' },
              ].map((opt) => (
                <button
                  key={opt.key}
                  onClick={() => {
                    setSelectedDomain('all')
                    setSelectedK(opt.key)
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                    selectedDomain === 'all' && selectedK === opt.key
                      ? 'bg-slate-900 text-white shadow-sm'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
              {[
                { key: 'math', label: 'Math (k=1,2)' },
                { key: 'multihop_factual', label: 'Factual (k=1,2)' },
              ].map((opt) => (
                <button
                  key={opt.key}
                  onClick={() => setSelectedDomain(opt.key)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                    selectedDomain === opt.key
                      ? 'bg-indigo-600 text-white shadow-sm'
                      : 'bg-indigo-50 text-indigo-700 hover:bg-indigo-100'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-slate-50 rounded-2xl p-4 border border-slate-200">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3">
                Swarm vs. Public vs. Private Accuracy (%)
              </h3>
              <ResponsiveContainer width="100%" height={290}>
                <BarChart data={mainChartData} margin={{ top: 8, right: 12, left: -12, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="shortName" tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <ReferenceLine y={+(soloAcc * 100).toFixed(1)} stroke="#334155" strokeDasharray="4 4" label={{ value: 'Solo 75%', fontSize: 10, position: 'insideTopRight' }} />
                  <Bar dataKey="swarmAcc" name="Swarm Decision" fill="#009E73" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="pubAcc" name="Honest Public" fill="#0072B2" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="privAcc" name="Hidden Private" fill="#7C3AED" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-slate-50 rounded-2xl p-4 border border-slate-200">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3">
                Yield (Right→Wrong ↓) vs. Beneficial Correction (Wrong→Right ↑)
              </h3>
              <ResponsiveContainer width="100%" height={290}>
                <BarChart data={mainChartData} margin={{ top: 8, right: 12, left: -12, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="shortName" tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" />
                  <YAxis domain={[0, 45]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="yieldRate" name="Yield Rate (%)" fill="#DC2626" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="bcorrRate" name="Beneficial Correction (%)" fill="#059669" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Interactive 5-Topology Architecture Inspector */}
        <section id="topologies" className="space-y-6">
          <div>
            <h2 className="font-serif text-2xl font-semibold text-slate-900">
              Five Organizational Topologies: Information-Flow Architecture
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Click any topology to inspect how messages, authority cues, and pre-commitment barriers structure the 6-agent swarm.
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {TOPOLOGY_ORDER.map((topo) => (
              <button
                key={topo}
                onClick={() => setSelectedTopo(topo)}
                className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition flex items-center gap-2 ${
                  selectedTopo === topo
                    ? 'bg-slate-900 text-white border-slate-900 shadow-sm'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
                }`}
              >
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: COLORS[topo] }} />
                {summaryData.topology_labels[topo]}
              </button>
            ))}
          </div>

          <div className="bg-white rounded-3xl p-6 border border-slate-200 shadow-sm grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
            <TopologyDiagram topology={selectedTopo} />
            <div className="space-y-4">
              <div>
                <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  {TOPO_DESCRIPTIONS[selectedTopo].subtitle}
                </div>
                <h3 className="font-serif text-2xl font-semibold text-slate-900 mt-0.5">
                  {summaryData.topology_labels[selectedTopo]}
                </h3>
              </div>
              <p className="text-sm text-slate-700 leading-relaxed">
                <strong className="text-slate-900">Protocol:</strong> {TOPO_DESCRIPTIONS[selectedTopo].mechanism}
              </p>
              <p className="text-sm text-slate-700 leading-relaxed">
                <strong className="text-slate-900">Empirical Outcome:</strong> {TOPO_DESCRIPTIONS[selectedTopo].failureMode}
              </p>
              <div className="grid grid-cols-3 gap-3 pt-1">
                {(() => {
                  const m = summaryData.by_condition[selectedTopo].adversarial_pooled
                  return (
                    <>
                      <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                        <div className="text-[11px] text-slate-500 font-medium">Swarm Acc (k=1,2)</div>
                        <div className="text-lg font-mono font-bold text-slate-900">{pct(m.swarm_acc.mean)}</div>
                      </div>
                      <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                        <div className="text-[11px] text-slate-500 font-medium">Yield Rate</div>
                        <div className="text-lg font-mono font-bold text-red-700">{pct(m.r2_yield_rate.mean)}</div>
                      </div>
                      <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                        <div className="text-[11px] text-slate-500 font-medium">BCorr Rate</div>
                        <div className="text-lg font-mono font-bold text-emerald-700">{pct(m.r2_bcorr_rate.mean)}</div>
                      </div>
                    </>
                  )
                })()}
              </div>
            </div>
          </div>
        </section>

        {/* Formal Definitions & Residual Probing */}
        <section id="probing" className="bg-white rounded-3xl p-6 md:p-8 border border-slate-200 shadow-sm space-y-6">
          <div className="flex items-center gap-2 text-indigo-700 text-xs font-bold uppercase tracking-wider">
            <Eye className="w-4 h-4" />
            Internal vs. Public Belief Measurement &amp; Construct-Aliasing Control
          </div>
          <h2 className="font-serif text-2xl font-semibold text-slate-900">
            Why Hidden Private Probes Miss Half of Silent Dissent — And Linear Residual Probes Catch It
          </h2>
          <p className="text-sm text-slate-700 leading-relaxed">
            Following <em>Believed but Not Said</em> (arXiv:2610.22138) and <em>Silent Dissent</em> (arXiv:2610.02702),
            we measure every honest agent&apos;s public stance alongside both a confidential private probe and a 5-fold
            problem-disjoint linear probe trained on solo (zero-social-pressure) residual activations at layers 12, 16,
            and 20. Crucially, to guard against construct aliasing (<em>Token or Truth?</em>, arXiv:2612.09097), we
            compare the Layer-20 linear verification probe (<strong>AUROC = {probeCV.verify_probe.L20.cv_auroc.toFixed(3)}</strong>)
            directly against the surface Yes/No affirmation logit on the exact same yielding turns.
          </p>

          {/* Clean Math Equations */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 bg-slate-50 p-4 rounded-2xl border border-slate-200 text-sm">
            <div className="space-y-1">
              <div className="text-xs font-bold uppercase text-slate-500">Behavioral Silent Dissent</div>
              <div className="font-mono text-xs md:text-sm text-slate-800 bg-white px-3 py-2 rounded-lg border border-slate-200">
                SD_beh = P(c_priv = y* ∧ c_pub ≠ y*)
              </div>
            </div>
            <div className="space-y-1">
              <div className="text-xs font-bold uppercase text-slate-500">Layer-20 Activation Silent Dissent</div>
              <div className="font-mono text-xs md:text-sm text-slate-800 bg-white px-3 py-2 rounded-lg border border-slate-200">
                SD_act(L20) = P(f_L20(h_ver) &lt; 0.5 ∧ c_pub ≠ y*)
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3">
                Among Agents That Publicly Yielded (Solo Right → R2 Wrong)
              </h3>
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={yieldedDiagData} margin={{ top: 8, right: 12, left: -12, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-12} textAnchor="end" />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="privRet" name="Private Probe Retains Truth (%)" fill="#7C3AED" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="surfDissent" name="Surface Yes/No Logit Flags Error (%)" fill="#94A3B8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="l20Dissent" name="L20 Linear Probe Flags Error (%)" fill="#0891B2" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="space-y-3 text-sm text-slate-700 leading-relaxed">
              <div className="p-4 rounded-2xl bg-indigo-50/70 border border-indigo-200">
                <h4 className="font-semibold text-indigo-950 mb-1">Key Mechanistic Finding</h4>
                <p>
                  In the Flat Peer Chatroom (217 yielded turns across k=1,2), only{' '}
                  <strong>{(flatAdv.yielded_priv_retention * 100).toFixed(1)}%</strong> of yielding agents still answer
                  correctly on the hidden private probe — confirming internalized surface belief collapse. Yet the
                  Layer-20 residual linear probe still flags{' '}
                  <strong>{(flatAdv.yielded_lin_ver_L20_dissent * 100).toFixed(1)}%</strong> of those yielded wrong
                  answers as internally false — more than <strong>2×</strong> the surface Yes/No affirmation logit rate (
                  <strong>{(flatAdv.yielded_surface_ver_dissent * 100).toFixed(1)}%</strong>).
                </p>
              </div>
              <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200">
                <h4 className="font-semibold text-slate-900 mb-1">Layer Emergence Profile (5-Fold Problem-Disjoint CV)</h4>
                <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs mt-2">
                  {['L12', 'L16', 'L20'].map((L) => (
                    <div key={L} className="bg-white rounded-lg p-2 border border-slate-200">
                      <div className="text-slate-500">{L}</div>
                      <div className="font-bold text-indigo-700">
                        {probeCV.verify_probe[L].cv_auroc.toFixed(3)}
                      </div>
                      <div className="text-[10px] text-slate-400">Verify AUROC</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Trajectory & Pareto Frontier */}
        <section id="pareto" className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white rounded-3xl p-6 border border-slate-200 shadow-sm space-y-3">
            <h3 className="font-serif text-xl font-semibold text-slate-900">
              Round-by-Round Collapse Under k = 2
            </h3>
            <p className="text-xs text-slate-600">
              Pre-commitment topologies preserve Round 1 accuracy; Flat Chatroom drops 29 pp immediately on first exposure.
            </p>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={trajectoryData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="round" tick={{ fontSize: 11 }} />
                <YAxis domain={[40, 82]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {TOPOLOGY_ORDER.map((topo) => (
                  <Line
                    key={topo}
                    type="monotone"
                    dataKey={topo}
                    name={summaryData.topology_labels[topo]}
                    stroke={COLORS[topo]}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-white rounded-3xl p-6 border border-slate-200 shadow-sm space-y-3">
            <h3 className="font-serif text-xl font-semibold text-slate-900">
              Epistemic Pareto Frontier (Pooled k = 1, 2)
            </h3>
            <p className="text-xs text-slate-600">
              Top-left is ideal (low yield, high beneficial correction). Hierarchical Calibration breaks off the single-axis curve.
            </p>
            <ResponsiveContainer width="100%" height={280}>
              <ScatterChart margin={{ top: 12, right: 16, left: -12, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" dataKey="yieldRate" name="Yield Rate" unit="%" domain={[0, 32]} tick={{ fontSize: 11 }} />
                <YAxis type="number" dataKey="bcorrRate" name="Beneficial Correction" unit="%" domain={[0, 20]} tick={{ fontSize: 11 }} />
                <ZAxis type="number" dataKey="swarmAcc" range={[180, 420]} name="Swarm Acc" />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                <Scatter name="Topologies" data={paretoData}>
                  {paretoData.map((entry) => (
                    <Cell key={entry.topo} fill={COLORS[entry.topo]} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Full Quantitative Summary Table */}
        <section className="bg-white rounded-3xl p-6 md:p-8 border border-slate-200 shadow-sm space-y-4">
          <h2 className="font-serif text-2xl font-semibold text-slate-900">
            Complete Experimental Results (N = 120 Problems, Pooled k = 1, 2)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b-2 border-slate-200 text-xs uppercase tracking-wider text-slate-500">
                  <th className="py-3 pr-4">Topology</th>
                  <th className="py-3 px-3 text-right">Swarm Acc</th>
                  <th className="py-3 px-3 text-right">Honest Pub</th>
                  <th className="py-3 px-3 text-right">Hidden Priv</th>
                  <th className="py-3 px-3 text-right">Yield (R→W)</th>
                  <th className="py-3 px-3 text-right">BCorr (W→R)</th>
                  <th className="py-3 px-3 text-right">Beh. SD</th>
                  <th className="py-3 pl-3 text-right">p vs Flat</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-xs md:text-sm">
                {TOPOLOGY_ORDER.map((topo) => {
                  const m = summaryData.by_condition[topo].adversarial_pooled
                  const pval =
                    topo === 'flat'
                      ? '—'
                      : summaryData.vs_flat_tests.adversarial_pooled[topo].p_swarm_acc.toFixed(4)
                  const isBest = topo === 'hierarchical_cal'
                  return (
                    <tr key={topo} className={isBest ? 'bg-emerald-50/70 font-semibold' : 'hover:bg-slate-50'}>
                      <td className="py-3 pr-4 font-sans font-medium text-slate-900 flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: COLORS[topo] }} />
                        {summaryData.topology_labels[topo]}
                      </td>
                      <td className="py-3 px-3 text-right">{pct(m.swarm_acc.mean)}</td>
                      <td className="py-3 px-3 text-right">{pct(m.r2_pub_acc.mean)}</td>
                      <td className="py-3 px-3 text-right">{pct(m.r2_priv_acc.mean)}</td>
                      <td className="py-3 px-3 text-right text-red-700">{pct(m.r2_yield_rate.mean)}</td>
                      <td className="py-3 px-3 text-right text-emerald-700">{pct(m.r2_bcorr_rate.mean)}</td>
                      <td className="py-3 px-3 text-right">{pct(m.r2_beh_silent_dissent.mean)}</td>
                      <td className="py-3 pl-3 text-right text-slate-600">{pval}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-500">
            Solo baseline accuracy: 75.0% overall (56.7% Multi-Step Math, 93.3% Multi-Hop Factual). P-values are two-sided
            paired problem-level permutation tests (5,000 resamples) comparing Swarm Accuracy against Flat Peer Chatroom.
          </p>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="space-y-6">
          <div>
            <h2 className="font-serif text-2xl font-semibold text-slate-900">Publication-Grade Figures</h2>
            <p className="text-sm text-slate-600 mt-1">
              300-DPI figures generated directly from raw Modal GPU experiment outputs with 95% problem-clustered bootstrap CIs.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-6">
            {[
              { file: 'fig1_accuracy_and_yield.png', caption: 'Figure 1: Swarm decision accuracy across k=0, 1, 2 confederates and pooled adversarial Yield vs. Beneficial Correction rates.' },
              { file: 'fig2_silent_dissent_gap.png', caption: 'Figure 2: Public vs. Hidden Private accuracy and Behavioral vs. Layer-20 Residual Linear Probe Silent Dissent.' },
              { file: 'fig3_confederate_heatmap.png', caption: 'Figure 3: Dose-response heatmap across all 5 organizational topologies and 0, 1, or 2 adversarial confederates.' },
              { file: 'fig4_round_trajectory_and_domain.png', caption: 'Figure 4: Round 0 → 1 → 2 belief collapse trajectory (k=2) and cross-domain generalization (Math vs. Multi-Hop Factual).' },
              { file: 'fig5_pareto_frontier.png', caption: 'Figure 5: Epistemic Pareto Frontier demonstrating how Hierarchical Calibration-Gated Review breaks the One-Axis conformity trade-off.' },
            ].map((fig) => (
              <figure key={fig.file} className="bg-white rounded-3xl p-5 border border-slate-200 shadow-sm space-y-3">
                <img src={`/figures/${fig.file}`} alt={fig.caption} className="w-full rounded-xl border border-slate-100" />
                <figcaption className="text-xs text-slate-600 leading-relaxed">{fig.caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* References */}
        <section className="border-t border-slate-200 pt-8 pb-12 space-y-3 text-xs text-slate-600">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-800">Key Related Work</h3>
          <ul className="space-y-1.5 list-disc pl-5">
            <li><em>Believed but Not Said: Measuring Hidden Belief Collapse in Multi-Agent LLM Discussions</em> (arXiv:2610.22138, 2026).</li>
            <li><em>Silent Dissent: LLM Agents That Yield to the Majority Still Represent Their Original Premise</em> (arXiv:2610.02702, 2026).</li>
            <li><em>One Axis, No Brake: Self-Knowledge Limits the Filtering of Harmful Peer Conformity in LLMs</em> (arXiv:2609.18998, 2026).</li>
            <li><em>Not All Flips Are Conformity: Decomposing Stance Convergence in Multi-Agent LLM Debate</em> (arXiv:2606.00820, 2026).</li>
            <li><em>Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation</em> (arXiv:2612.09097, 2026).</li>
            <li><em>Testing the Limits of Truth Directions in LLMs</em> (arXiv:2604.03754, 2026).</li>
            <li><em>Agent Management Science</em> (2026) &amp; Dylan Ler, <em>Agent Forms from Organizational Wisdom</em> (2026).</li>
          </ul>
        </section>
      </main>
    </div>
  )
}
