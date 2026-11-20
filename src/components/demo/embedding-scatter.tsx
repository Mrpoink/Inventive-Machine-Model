"use client";

import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

import { CLUSTER_COLORS, type TokenPoint } from "@/lib/results";

type Props = {
  points: TokenPoint[];
  highlightCluster: number | "all";
};

export function EmbeddingScatter({ points, highlightCluster }: Props) {
  const visible =
    highlightCluster === "all"
      ? points
      : points.filter((p) => p.true_cluster === highlightCluster);

  const byCluster = new Map<number, TokenPoint[]>();
  for (const p of visible) {
    const list = byCluster.get(p.true_cluster) ?? [];
    list.push(p);
    byCluster.set(p.true_cluster, list);
  }

  return (
    <div className="h-[340px] w-full sm:h-[420px]">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 12, right: 12, bottom: 12, left: 0 }}>
          <CartesianGrid stroke="rgba(255,255,255,0.06)" />
          <XAxis
            type="number"
            dataKey="x"
            name="PC1"
            tick={{ fill: "#8a9a94", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
            tickLine={false}
          />
          <YAxis
            type="number"
            dataKey="y"
            name="PC2"
            tick={{ fill: "#8a9a94", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
            tickLine={false}
          />
          <ZAxis range={[60, 60]} />
          <Tooltip
            cursor={{ strokeDasharray: "3 3" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0].payload as TokenPoint;
              return (
                <div className="border border-[var(--ink-line)] bg-[var(--ink-deep)] px-3 py-2 font-mono text-xs text-[var(--ink-foam)] shadow-lg">
                  <div>token {p.token_id}</div>
                  <div>
                    true c{p.true_cluster} / slot {p.true_slot}
                  </div>
                  <div>
                    pred c{p.pred_cluster} / code [{p.pred_code.join(",")}]
                  </div>
                </div>
              );
            }}
          />
          {[...byCluster.entries()].map(([cluster, rows]) => (
            <Scatter
              key={cluster}
              name={`cluster ${cluster}`}
              data={rows}
              fill={CLUSTER_COLORS[cluster % CLUSTER_COLORS.length]}
            />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}
