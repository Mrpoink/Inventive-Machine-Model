"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { TrainRow } from "@/lib/results";

type Props = {
  history: TrainRow[];
};

export function TrainingChart({ history }: Props) {
  const data = history.map((row) => ({
    step: row.step,
    loss: Number(row.loss.toFixed(3)),
    acc: Number((row.token_acc * 100).toFixed(1)),
    phase: row.phase,
  }));

  return (
    <div className="h-[280px] w-full sm:h-[320px]">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
          <CartesianGrid stroke="rgba(255,255,255,0.06)" />
          <XAxis
            dataKey="step"
            tick={{ fill: "#8a9a94", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
            tickLine={false}
          />
          <YAxis
            yAxisId="loss"
            tick={{ fill: "#8a9a94", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
            tickLine={false}
          />
          <YAxis
            yAxisId="acc"
            orientation="right"
            domain={[0, 100]}
            tick={{ fill: "#8a9a94", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
            tickLine={false}
          />
          <Tooltip
            contentStyle={{
              background: "#0b1512",
              border: "1px solid rgba(255,255,255,0.12)",
              borderRadius: 0,
              fontFamily: "ui-monospace, monospace",
              fontSize: 12,
            }}
          />
          <Legend />
          <Line
            yAxisId="loss"
            type="monotone"
            dataKey="loss"
            name="Loss"
            stroke="#f0a35e"
            strokeWidth={2}
            dot={false}
          />
          <Line
            yAxisId="acc"
            type="monotone"
            dataKey="acc"
            name="Accuracy %"
            stroke="#5ec2a8"
            strokeWidth={2}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
