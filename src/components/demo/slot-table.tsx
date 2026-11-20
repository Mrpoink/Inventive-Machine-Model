"use client";

import { CLUSTER_COLORS, type Results } from "@/lib/results";

type Props = {
  results: Results;
  selectedCluster: number | "all";
};

export function SlotTable({ results, selectedCluster }: Props) {
  const codes = results.architecture.canonical_slot_codes;
  const points =
    selectedCluster === "all"
      ? results.points
      : results.points.filter((p) => p.true_cluster === selectedCluster);

  return (
    <div className="space-y-6">
      <div>
        <h3 className="font-[family-name:var(--font-display)] text-lg text-[var(--ink-foam)]">
          Shared diagonal codes
        </h3>
        <p className="mt-1 max-w-2xl text-sm text-[var(--ink-mute)]">
          Every cluster reuses the same within-cluster positions. Slot{" "}
          <span className="font-mono text-[var(--ember)]">s</span> always sits at{" "}
          <span className="font-mono text-[var(--ember)]">(s,s,s,s,s)</span> —
          globally, not per-cluster.
        </p>
        <div className="mt-4 grid gap-2 sm:grid-cols-5">
          {Object.entries(codes).map(([slot, code]) => (
            <div
              key={slot}
              className="border border-[var(--ink-line)] bg-black/25 px-3 py-3 font-mono text-xs text-[var(--ink-foam)]"
            >
              <div className="text-[10px] uppercase tracking-[0.16em] text-[var(--ink-faint)]">
                slot {slot}
              </div>
              <div className="mt-2 text-[var(--ember)]">[{code.join(", ")}]</div>
            </div>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto border border-[var(--ink-line)]">
        <div
          className="border-b border-[var(--ink-line)] bg-black/20 px-3 py-2 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ember)]"
          data-testid="slot-table-filter"
        >
          {selectedCluster === "all"
            ? `Token table · ${points.length} rows`
            : `Token table · cluster C${selectedCluster} · ${points.length} rows`}
        </div>
        <table className="min-w-full text-left text-sm">
          <thead className="bg-black/30 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-faint)]">
            <tr>
              <th className="px-3 py-2">Token</th>
              <th className="px-3 py-2">True</th>
              <th className="px-3 py-2">Predicted</th>
              <th className="px-3 py-2">Code</th>
              <th className="px-3 py-2">Diag</th>
            </tr>
          </thead>
          <tbody>
            {points.map((p) => (
              <tr
                key={p.token_id}
                className="border-t border-[var(--ink-line)] font-mono text-xs text-[var(--ink-foam)]"
              >
                <td className="px-3 py-2">{p.token_id}</td>
                <td className="px-3 py-2">
                  <span
                    className="inline-block h-2 w-2 rounded-full"
                    style={{
                      background:
                        CLUSTER_COLORS[p.true_cluster % CLUSTER_COLORS.length],
                    }}
                  />{" "}
                  c{p.true_cluster}/s{p.true_slot}
                </td>
                <td className="px-3 py-2">
                  c{p.pred_cluster}/s{p.pred_slot ?? "—"}
                </td>
                <td className="px-3 py-2 text-[var(--ember)]">
                  [{p.pred_code.join(",")}]
                </td>
                <td className="px-3 py-2">
                  {p.on_diagonal ? (
                    <span className="text-[var(--mint)]">yes</span>
                  ) : (
                    <span className="text-rose-300">no</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
