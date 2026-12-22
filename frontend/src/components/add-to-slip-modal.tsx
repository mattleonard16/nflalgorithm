"use client";

import { useState } from "react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { cn, marketName, sideLabel } from "@/lib/utils";
import { recordBet } from "@/lib/api";
import { useAuth } from "@/lib/auth-context";
import type { ValueBet } from "@/lib/types";
import { CheckCircle2, X } from "lucide-react";

interface AddToSlipModalProps {
  bet: ValueBet;
  season: number;
  week: number;
  onClose: () => void;
}

export function AddToSlipModal({
  bet,
  season,
  week,
  onClose,
}: AddToSlipModalProps) {
  // Units, not bet.stake: the card's stake is portfolio dollars against the
  // model bankroll, so prefilling it here would record dollars as units.
  const [stake, setStake] = useState<string>("1.00");
  const [sportsbook, setSportsbook] = useState<string>(bet.sportsbook ?? "");
  const { user } = useAuth();
  const [recorded, setRecorded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The backend requires an explicit side. Never guess one: a bet recorded on
  // the wrong side grades backwards.
  const rawSide = bet.side?.toLowerCase();
  const side = rawSide === "over" || rawSide === "under" ? rawSide : null;
  const stakeNum = parseFloat(stake);
  const isValidStake = !isNaN(stakeNum) && stakeNum > 0;

  const handleSubmit = async () => {
    if (!isValidStake) return;
    if (!side) {
      setError("This bet has no over/under side, so it can't be added to your slip.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await recordBet({
        season,
        week,
        player_id: bet.player_id,
        player_name: bet.player_name,
        market: bet.market,
        sportsbook: sportsbook || bet.sportsbook,
        side,
        line: bet.line,
        price: Math.round(bet.price),
        stake_units: stakeNum,
        model_edge: bet.edge_percentage,
        confidence_tier: bet.confidence_tier ?? null,
      });
      setRecorded(true);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to record bet."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const potentialProfit =
    isValidStake
      ? bet.price > 0
        ? (stakeNum * bet.price) / 100
        : (stakeNum * 100) / Math.abs(bet.price)
      : 0;

  return (
    /* Backdrop */
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
      onClick={onClose}
    >
      {/* Modal */}
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Add to bet slip"
        className="relative w-full max-w-sm mx-4 rounded-xl bg-[#0d1220] border border-slate-700/60 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between p-5 border-b border-slate-800/50">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">Add to Bet Slip</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {bet.player_name ?? bet.player_id} — {marketName(bet.market)}
            </p>
          </div>
          <button
            onClick={onClose}
            aria-label="Close"
            className="text-slate-600 hover:text-slate-300 transition-colors ml-3 mt-0.5"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Bet summary */}
        <div className="px-5 pt-4 pb-2 grid grid-cols-3 gap-3 text-center">
          <div className="bg-slate-800/30 rounded-lg py-2.5">
            <p className="text-[10px] text-slate-600 uppercase tracking-wider mb-1">Line</p>
            <p className="text-base font-bold text-slate-200 font-[family-name:var(--font-jetbrains)]">
              {side ? sideLabel(side) : "?"} {bet.line?.toFixed(1)}
            </p>
          </div>
          <div className="bg-slate-800/30 rounded-lg py-2.5">
            <p className="text-[10px] text-slate-600 uppercase tracking-wider mb-1">Price</p>
            <p className="text-base font-bold text-slate-200 font-[family-name:var(--font-jetbrains)]">
              {bet.price > 0 ? `+${bet.price}` : bet.price}
            </p>
          </div>
          <div className="bg-slate-800/30 rounded-lg py-2.5">
            <p className="text-[10px] text-slate-600 uppercase tracking-wider mb-1">Edge</p>
            <p
              className={cn(
                "text-base font-bold font-[family-name:var(--font-jetbrains)]",
                bet.edge_percentage >= 0.1
                  ? "text-emerald-400"
                  : bet.edge_percentage >= 0.05
                  ? "text-amber-400"
                  : "text-slate-400"
              )}
            >
              {(bet.edge_percentage * 100).toFixed(1)}%
            </p>
          </div>
        </div>

        {recorded ? (
          <div className="px-5 pb-5 pt-3 space-y-4 text-center" role="status">
            <CheckCircle2 className="mx-auto h-8 w-8 text-emerald-400" />
            <div>
              <p className="text-sm font-medium text-slate-100">
                {stakeNum.toFixed(2)}u added to your slip
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Find it under My Slip. It settles when the week is graded.
              </p>
            </div>
            <Button size="sm" onClick={onClose} className="w-full bg-primary text-primary-foreground hover:bg-amber-300">
              Done
            </Button>
          </div>
        ) : !user ? (
          <div className="px-5 pb-5 pt-3 space-y-4 text-center">
            <p className="text-sm text-slate-300">Sign in to save bets and track your record.</p>
            <div className="flex gap-2">
              <Button asChild variant="ghost" size="sm" className="flex-1 text-slate-300 hover:bg-slate-800/50">
                <Link href="/signup">Create account</Link>
              </Button>
              <Button asChild size="sm" className="flex-1 bg-primary text-primary-foreground hover:bg-amber-300">
                <Link href="/login">Sign in</Link>
              </Button>
            </div>
          </div>
        ) : (
        <div className="px-5 pb-5 space-y-4 mt-2">
          {/* Sportsbook */}
          <div className="space-y-1.5">
            <Label className="text-xs text-slate-500 uppercase tracking-wider">
              Sportsbook
            </Label>
            <Input
              value={sportsbook}
              onChange={(e) => setSportsbook(e.target.value)}
              placeholder="e.g. DraftKings"
              className="bg-slate-900/60 border-slate-700 text-slate-200 text-sm h-9 placeholder:text-slate-700"
            />
          </div>

          {/* Stake */}
          <div className="space-y-1.5">
            <Label className="text-xs text-slate-500 uppercase tracking-wider">
              Stake (units)
            </Label>
            <Input
              type="number"
              min="0.01"
              step="0.1"
              value={stake}
              onChange={(e) => setStake(e.target.value)}
              className="bg-slate-900/60 border-slate-700 text-slate-200 text-sm h-9"
            />
          </div>

          {/* Profit estimate */}
          {isValidStake && (
            <div className="flex items-center justify-between text-xs px-1">
              <span className="text-slate-600">Est. profit if win</span>
              <span className="text-emerald-400 font-mono font-medium">
                +{potentialProfit.toFixed(2)}u
              </span>
            </div>
          )}

          {/* Error */}
          {!side && !error && (
            <p className="text-xs text-amber-400 bg-amber-900/10 border border-amber-800/30 rounded-md px-3 py-2">
              This bet has no over/under side, so it can&apos;t be added to your slip.
            </p>
          )}
          {error && (
            <p className="text-xs text-red-400 bg-red-900/10 border border-red-800/30 rounded-md px-3 py-2">
              {error}
            </p>
          )}

          {/* Actions */}
          <div className="flex gap-2 pt-1">
            <Button
              variant="ghost"
              size="sm"
              onClick={onClose}
              className="flex-1 text-slate-500 hover:text-slate-300 hover:bg-slate-800/50"
            >
              Cancel
            </Button>
            <Button
              size="sm"
              onClick={handleSubmit}
              disabled={submitting || !isValidStake || !side}
              className="flex-1 bg-primary text-primary-foreground hover:bg-amber-300 disabled:opacity-50"
            >
              {submitting ? "Recording…" : "Add to Slip"}
            </Button>
          </div>
        </div>
        )}
      </div>
    </div>
  );
}
