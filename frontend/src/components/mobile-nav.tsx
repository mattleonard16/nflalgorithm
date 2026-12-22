"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LogOut, Menu, Settings, User, X } from "lucide-react";
import { isNavActive, nbaNavItems, nflNavItems } from "@/components/sidebar";
import { useAuth } from "@/lib/auth-context";
import { cn } from "@/lib/utils";

// The pages worth a thumb-reachable slot. Everything else is under More, so
// adding a page to the sidebar's list never leaves it unreachable on a phone.
const DOCK_HREFS = {
  nfl: ["/", "/bets", "/performance", "/analytics"],
  nba: ["/nba", "/nba/players", "/nba/schedule", "/bets"],
};

const sheetItem =
  "flex min-h-11 items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors";

export function MobileNav({ pathname }: { pathname: string }) {
  const router = useRouter();
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);

  const sport = pathname.startsWith("/nba") ? "nba" : "nfl";
  const items = sport === "nba" ? nbaNavItems : nflNavItems;
  const dockItems = DOCK_HREFS[sport].flatMap((href) => items.filter((item) => item.href === href));
  const moreItems = [
    ...items.filter((item) => !DOCK_HREFS[sport].includes(item.href)),
    { title: "Settings", href: "/settings", icon: Settings },
  ];
  const activeColor = sport === "nba" ? "bg-blue-400/10 text-blue-300" : "bg-amber-400/10 text-amber-300";
  const moreActive = moreItems.some((item) => isNavActive(pathname, item.href));

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  const close = () => setOpen(false);
  const handleLogout = async () => {
    close();
    await logout();
    router.push("/login");
  };

  return (
    <div className="md:hidden">
      {open && (
        <>
          <div className="fixed inset-0 z-40 bg-black/60" aria-hidden="true" onClick={close} />
          <div
            id="mobile-more"
            className="fixed inset-x-3 bottom-[5.5rem] z-50 max-h-[70vh] space-y-3 overflow-auto rounded-2xl border border-slate-700/60 bg-[#0d1220] p-3 shadow-2xl shadow-black/40"
          >
            <div className="flex gap-1 rounded-lg border border-slate-800/50 bg-slate-900/60 p-1">
              {(["nfl", "nba"] as const).map((option) => (
                <Link
                  key={option}
                  href={option === "nba" ? "/nba" : "/"}
                  onClick={close}
                  aria-current={sport === option ? "true" : undefined}
                  className={cn(
                    "flex min-h-10 flex-1 items-center justify-center rounded-md text-xs font-semibold uppercase",
                    sport === option ? activeColor : "text-slate-400"
                  )}
                >
                  {option}
                </Link>
              ))}
            </div>
            <nav aria-label="More pages">
              {moreItems.map((item) => {
                const Icon = item.icon;
                const active = isNavActive(pathname, item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={close}
                    className={cn(sheetItem, active ? activeColor : "text-slate-300 hover:bg-slate-800/60")}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    {item.title}
                  </Link>
                );
              })}
            </nav>
            <div className="border-t border-slate-800/60 pt-2">
              {user ? (
                <>
                  <p className="truncate px-3 py-1 text-xs text-slate-500">{user.name || user.email}</p>
                  <button
                    type="button"
                    onClick={handleLogout}
                    className={cn(sheetItem, "w-full text-slate-300 hover:bg-red-500/10 hover:text-red-400")}
                  >
                    <LogOut className="h-4 w-4 shrink-0" />
                    Log out
                  </button>
                </>
              ) : (
                <Link
                  href="/login"
                  onClick={close}
                  className={cn(sheetItem, "text-slate-300 hover:bg-slate-800/60")}
                >
                  <User className="h-4 w-4 shrink-0" />
                  Sign in
                </Link>
              )}
            </div>
          </div>
        </>
      )}

      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-3 bottom-3 z-50 grid grid-cols-5 rounded-2xl border border-slate-700/60 bg-[#0d1220]/95 p-1.5 shadow-2xl shadow-black/40 backdrop-blur-xl"
      >
        {dockItems.map((item) => {
          const Icon = item.icon;
          return (
            <Link
              key={item.href}
              href={item.href}
              onClick={close}
              className={cn(
                "flex min-h-12 flex-col items-center justify-center gap-1 rounded-xl text-[10px] font-semibold transition-colors",
                isNavActive(pathname, item.href)
                  ? activeColor
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-300"
              )}
            >
              <Icon className="h-4 w-4" />
              {item.title}
            </Link>
          );
        })}
        <button
          type="button"
          onClick={() => setOpen((current) => !current)}
          aria-expanded={open}
          aria-controls="mobile-more"
          className={cn(
            "flex min-h-12 flex-col items-center justify-center gap-1 rounded-xl text-[10px] font-semibold transition-colors",
            open || moreActive ? activeColor : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-300"
          )}
        >
          {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          More
        </button>
      </nav>
    </div>
  );
}
