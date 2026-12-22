/**
 * TypeScript types for NFL Algorithm API responses
 */

// Explainability payload
export interface WhyPayload {
  model: {
    mu: number | null;
    sigma: number | null;
    context_sensitivity: number | null;
  };
  volume: {
    target_share: number | null;
  };
  volatility: {
    score: number | null;
  };
  confidence: {
    total: number | null;
    tier?: string | null;
    edge_pct?: number | null;
    p_win?: number | null;
  };
  risk: {
    correlation_group: string | null;
    exposure_warning: string | null;
    risk_adjusted_kelly: number | null;
  };
  agents: {
    decision: string | null;
    merged_confidence: number | null;
    votes: Record<string, string> | null;
    top_rationale: string | null;
  };
}

// Data health check result
export interface DataHealthCheck {
  check: string;
  status: "pass" | "warn" | "fail";
  [key: string]: unknown;
}

export interface DataHealth {
  overall: "pass" | "warn" | "fail";
  checks: DataHealthCheck[];
  season: number;
  week: number;
}

// Agent review status
export interface AgentReviewStatus {
  run_id: string;
  reviewed: boolean;
  reviewed_at: string | null;
  decision_count: number;
}

// Pipeline run
export interface PipelineRun {
  run_id: string;
  job_id: string | null;
  season: number;
  week: number;
  status: "queued" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
  stages_requested: number;
  stages_completed: number;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
  report_json: Record<string, unknown> | null;
  data_health: DataHealth | null;
  source: "api" | "cli" | "scheduler" | "legacy" | null;
  attempts: number;
  max_attempts: number;
  worker_id: string | null;
  cancel_requested: boolean;
  available_at: string | null;
  stages: PipelineStageRun[];
}

export interface PipelineStageRun {
  name: string;
  ordinal: number;
  status: "running" | "completed" | "failed";
  attempt: number;
  started_at: string | null;
  finished_at: string | null;
  result: Record<string, unknown> | null;
  error_message: string | null;
}

export interface ArchitectureLevel {
  id: "entry" | "control" | "execution" | "pipeline" | "decision" | "persistence";
  level: number;
  title: string;
  tone: "blue" | "amber" | "green" | "purple";
  nodes: string[];
}

export interface ArchitectureStatus {
  database_backend: string;
  queue: Record<string, number>;
  workers_active: number;
  artifact_count: number;
  decision_count: number;
  read_model_rows: number;
  recent_runs: PipelineRun[];
  levels: ArchitectureLevel[];
}

// Risk & correlation types
export interface CorrelationPlayer {
  player_id: string;
  player_name: string | null;
  market: string;
  team: string | null;
}

export interface CorrelationGroup {
  group: string;
  type: string;
  players: CorrelationPlayer[];
  combined_stake: number;
}

export interface TeamStack {
  team: string;
  count: number;
  player_ids: string[];
}

export interface CorrelationResponse {
  correlation_groups: CorrelationGroup[];
  team_stacks: TeamStack[];
}

export interface Guardrails {
  max_team_exposure: number;
  max_game_exposure: number;
  max_player_exposure: number;
}

export interface ExposureItem {
  team?: string;
  game?: string;
  stake: number;
  fraction: number;
}

export interface RiskWarning {
  player_id: string;
  player_name: string | null;
  warning: string;
}

export interface RiskSummary {
  total_stake: number;
  bankroll: number;
  team_exposure: ExposureItem[];
  game_exposure: ExposureItem[];
  guardrails: Guardrails;
  warnings: RiskWarning[];
}

export interface ValueBet {
  player_id: string;
  player_name: string | null;
  position: string | null;
  team: string | null;
  opponent: string | null;
  market: string;
  sportsbook: string;
  line: number;
  price: number;
  side?: "over" | "under" | null;
  mu: number;
  sigma: number;
  p_win: number;
  edge_percentage: number;
  expected_roi: number;
  kelly_fraction: number;
  stake: number;
  confidence_tier: "Premium" | "Strong" | "Marginal" | "Pass";
  confidence_score?: number;
  event_id?: string;
  generated_at?: string;
  recommendation?: "BET" | "PASS";
  why?: WhyPayload;
}

export interface ValueBetsResponse {
  season: number;
  week: number;
  total_count: number;
  filtered_count: number;
  /** Model behind the week's projections; null when none are stored. */
  model_version?: string | null;
  bets: ValueBet[];
}

export interface WeeklyPerformance {
  season: number;
  week: number;
  total_bets: number;
  wins: number;
  losses: number;
  pushes: number;
  profit_units: number;
  roi_pct: number;
  avg_edge: number;
  best_bet: string | null;
  worst_bet: string | null;
}

export interface PerformanceResponse {
  total_bets: number;
  total_wins: number;
  total_losses: number;
  total_profit: number;
  overall_roi: number;
  win_rate: number;
  weeks: WeeklyPerformance[];
}

export interface BetOutcome {
  bet_id: string;
  player_name: string | null;
  market: string;
  line: number;
  side?: string | null;
  sportsbook?: string | null;
  price?: number | null;
  edge_at_placement?: number | null;
  actual_result: number | null;
  result: string | null;
  profit_units: number | null;
  confidence_tier: string | null;
}

export interface FeedFreshness {
  feed: string;
  as_of: string | null;
  age_minutes: number | null;
  status: "FRESH" | "STALE";
}

export interface HealthResponse {
  status: "ACTIVE" | "MAINTENANCE" | "UNKNOWN";
  last_update: string | null;
  feeds: FeedFreshness[];
}

export interface AvailableWeek {
  season: number;
  week: number;
}

export interface ProjectionPick {
  player_id: string;
  player_name: string;
  position: string | null;
  team: string | null;
  opponent: string | null;
  home_team?: string | null;
  away_team?: string | null;
  is_home?: boolean | null;
  market: string;
  market_label: string;
  /** Null when the viewer is not signed in — projected values are gated. */
  mu: number | null;
  sigma: number | null;
  model_version: string;
  generated_at: string;
  depth_rank?: number | null;
  is_starter?: boolean;
  injury_status?: string | null;
  roster_status?: string | null;
}

export interface ProjectionWeeksResponse {
  available_weeks: AvailableWeek[];
}

export interface ProjectionsResponse {
  season: number;
  week: number;
  total_count: number;
  /** False when the viewer is signed out; picks then carry null mu/sigma. */
  values_visible: boolean;
  picks: ProjectionPick[];
}

export interface MetaResponse {
  available_weeks: AvailableWeek[];
  sportsbooks: string[];
  markets: string[];
}

export interface EdgeDistribution {
  /** Percent range labels, e.g. "10–20%" */
  bins: string[];
  counts: number[];
}

export interface PositionStats {
  position: string;
  count: number;
  avg_edge: number;
}

export interface MarketStats {
  market: string;
  count: number;
  avg_edge: number;
}

// Filter state for dashboard
export interface DashboardFilters {
  season: number;
  week: number;
  minEdge: number;
  bestLineOnly: boolean;
  sportsbook?: string;
  market?: string;
  position?: string;
}

// Authentication types
export interface User {
  id: string;
  email: string;
  name: string | null;
  subscription_tier: string;
  bankroll: number;
  created_at: string;
}

export interface AuthResponse {
  session_id: string;
  expires_at: string;
  user: User;
}

// Weekly summary types for sidebar widget
export interface EdgeTierPerformance {
  tier: string;
  min_edge: number;
  max_edge: number;
  total: number;
  wins: number;
  losses: number;
  win_rate: number;
}

// Mirrors a weekly_performance row from /api/weekly-summary.
export interface WeeklySummaryItem {
  season: number;
  week: number;
  total_bets: number;
  wins: number;
  losses: number;
  pushes: number;
  profit_units: number;
  roi_pct: number;
  avg_edge: number;
  // Not yet emitted by the API; consumers must tolerate its absence.
  by_edge_tier?: EdgeTierPerformance[];
}

export interface WeeklySummaryResponse {
  weeks: WeeklySummaryItem[];
}

// ── User Bet Slip ─────────────────────────────────────────────────────────────

// Mirrors a row from GET /api/user/bets (columns of user_bets). `outcome` and
// `graded_at` stay null until the bet is graded.
export interface UserBet {
  bet_id: string;
  season: number | null;
  week: number | null;
  player_id: string;
  player_name: string | null;
  market: string;
  sportsbook: string;
  side: "over" | "under" | string;
  line: number;
  price: number;
  stake_units: number;
  stake_dollars: number | null;
  model_edge: number | null;
  confidence_tier: string | null;
  placed_at: string;
  actual_result: number | null;
  outcome: string | null;
  profit_units: number | null;
  profit_dollars: number | null;
  graded_at: string | null;
}

export interface UserStats {
  total_bets: number;
  wins: number;
  losses: number;
  pushes: number;
  total_profit: number;
  avg_edge: number;
  roi: number;
}

// Mirrors BetCreate in api/server.py (POST /api/user/bets). `price` is an
// integer American price on the backend.
export interface RecordBetPayload {
  season: number;
  week: number;
  player_id: string;
  market: string;
  sportsbook: string;
  side: "over" | "under";
  line: number;
  price: number;
  stake_units: number;
  player_name?: string | null;
  model_edge?: number | null;
  confidence_tier?: string | null;
  stake_dollars?: number | null;
}

// Mirrors UserPreferences in api/auth.py (GET/PUT /api/user/preferences).
// Edge, Kelly fraction, and max stake are fractions (0.05 = 5%).
export interface UserPreferences {
  default_min_edge: number;
  default_kelly_fraction: number;
  default_max_stake: number;
  best_line_only: boolean;
  show_synthetic_odds: boolean;
  defense_multipliers: boolean;
  weather_adjustments: boolean;
  injury_weighting: boolean;
  preferred_sportsbooks: string | null;
  preferred_markets: string | null;
}
