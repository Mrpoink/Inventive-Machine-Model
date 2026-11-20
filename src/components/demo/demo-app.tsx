"use client";

import { useMemo, useState } from "react";

import { ArchitectureFlow } from "@/components/demo/architecture-flow";
import { EmbeddingScatter } from "@/components/demo/embedding-scatter";
import { SlotTable } from "@/components/demo/slot-table";
import { TrainingChart } from "@/components/demo/training-chart";
import { CLUSTER_COLORS, pct, type Results } from "@/lib/results";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";

type Props = {
  results: Results;
};

export function DemoApp({ results }: Props) {
  const [clusterFilter, setClusterFilter] = useState<number | "all">("all");
  const clusters = useMemo(
    () => Array.from({ length: results.config.n_clusters }, (_, i) => i),
    [results.config.n_clusters]
  );

  return (
    <div className="min-h-screen text-[var(--ink-foam)]">
      <header className="relative isolate min-h-[100svh] overflow-hidden">
        <div className="absolute inset-0 bg-[radial-gradient(120%_80%_at_10%_0%,#1a3d34_0%,transparent_55%),radial-gradient(90%_70%_at_90%_20%,#3a2a12_0%,transparent_50%),linear-gradient(160deg,#07110e_0%,#0c1a16_45%,#10140f_100%)]" />
        <div className="absolute inset-0 opacity-[0.35] [background-image:linear-gradient(rgba(255,255,255,0.04)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.04)_1px,transparent_1px)] [background-size:72px_72px] [mask-image:radial-gradient(ellipse_at_center,black_30%,transparent_75%)]" />
        <div className="grain absolute inset-0 opacity-40" />

        <div className="relative mx-auto flex min-h-[100svh] max-w-6xl flex-col justify-between px-5 pb-10 pt-8 sm:px-8 sm:pb-14 sm:pt-10">
          <div className="flex items-center justify-between gap-4">
            <p className="font-[family-name:var(--font-display)] text-2xl tracking-[0.08em] text-[var(--ember)] sm:text-3xl">
              SLOTFORM
            </p>
            <a
              href="#lab"
              className="font-mono text-[11px] uppercase tracking-[0.18em] text-[var(--ink-mute)] transition hover:text-[var(--ember)]"
            >
              Open lab ↓
            </a>
          </div>

          <div className="grid flex-1 items-center gap-10 py-12 lg:grid-cols-[1.05fr_0.95fr] lg:gap-14">
            <div className="animate-rise">
              <h1 className="max-w-xl font-[family-name:var(--font-display)] text-[clamp(2.4rem,6vw,4.4rem)] leading-[0.95] tracking-[-0.02em] text-[var(--ink-foam)]">
                Embeddings from clusters, not a fixed vocab.
              </h1>
              <p className="mt-5 max-w-md text-base leading-relaxed text-[var(--ink-mute)] sm:text-lg">
                Front layers pick a cluster. A shared 5×5 bottleneck picks the
                token&apos;s position inside that cluster. Same slot codes
                everywhere — so new clusters reuse the same geometry.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-3">
                <Button
                  asChild
                  className="rounded-none bg-[var(--ember)] px-5 py-6 font-mono text-xs uppercase tracking-[0.16em] text-[#1a1208] hover:bg-[var(--ember-hot)]"
                >
                  <a href="#lab">See trained run</a>
                </Button>
                <Button
                  asChild
                  variant="outline"
                  className="rounded-none border-[var(--ink-line)] bg-transparent px-5 py-6 font-mono text-xs uppercase tracking-[0.16em] text-[var(--ink-foam)] hover:bg-white/5"
                >
                  <a href="#answer">Does it work?</a>
                </Button>
              </div>
            </div>

            <div className="animate-rise-delay">
              <ArchitectureFlow />
            </div>
          </div>

          <div className="flex flex-wrap gap-6 border-t border-[var(--ink-line)] pt-5 font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-faint)]">
            <span>from scratch · no pretrained tokenizer</span>
            <span>
              {results.config.n_clusters} clusters × {results.config.n_slots}{" "}
              shared slots
            </span>
            <span>
              {results.config.n_axes}×{results.config.n_options} discrete funnel
            </span>
          </div>
        </div>
      </header>

      <main className="relative bg-[var(--ink-deep)]">
        <section
          id="answer"
          className="mx-auto max-w-6xl border-b border-[var(--ink-line)] px-5 py-16 sm:px-8 sm:py-20"
        >
          <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--ember)]">
            Verdict
          </p>
          <h2 className="mt-3 max-w-3xl font-[family-name:var(--font-display)] text-3xl leading-tight sm:text-4xl">
            {results.answer.can_create_own_embeddings
              ? "Yes — a transformer-like stack can invent its own embeddings this way."
              : "Not verified in this run."}
          </h2>
          <p className="mt-4 max-w-2xl text-[var(--ink-mute)]">
            {results.answer.summary}
          </p>
          <ul className="mt-8 grid gap-3 sm:grid-cols-2">
            {results.answer.caveats.map((c) => (
              <li
                key={c}
                className="border border-[var(--ink-line)] bg-black/20 px-4 py-3 text-sm text-[var(--ink-mute)]"
              >
                {c}
              </li>
            ))}
          </ul>
        </section>

        <section
          id="lab"
          className="mx-auto max-w-6xl px-5 py-16 sm:px-8 sm:py-20"
        >
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--ember)]">
                Live artifact
              </p>
              <h2 className="mt-2 font-[family-name:var(--font-display)] text-3xl sm:text-4xl">
                Trained Slotform run
              </h2>
            </div>
            <div className="flex flex-wrap gap-2">
              <Metric
                label="Cluster"
                value={pct(results.metrics.cluster_accuracy)}
              />
              <Metric
                label="Slot / diagonal"
                value={`${pct(results.metrics.slot_accuracy)} / ${pct(results.metrics.diagonal_rate)}`}
              />
              <Metric
                label="Tiny LM next-token"
                value={pct(results.metrics.transformer_next_token_accuracy)}
              />
            </div>
          </div>

          <div className="mt-10 flex flex-wrap items-center gap-2">
            <FilterChip
              active={clusterFilter === "all"}
              onClick={() => setClusterFilter("all")}
              label="All clusters"
            />
            {clusters.map((c) => (
              <FilterChip
                key={c}
                active={clusterFilter === c}
                onClick={() => setClusterFilter(c)}
                label={`C${c}`}
                color={CLUSTER_COLORS[c % CLUSTER_COLORS.length]}
              />
            ))}
            <p
              className="w-full font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ember)] sm:ml-2 sm:w-auto"
              data-testid="cluster-filter-status"
            >
              {clusterFilter === "all"
                ? `Showing all ${results.points.length} tokens`
                : `Showing cluster C${clusterFilter} · ${
                    results.points.filter((p) => p.true_cluster === clusterFilter)
                      .length
                  } tokens`}
            </p>
          </div>

          <div className="mt-8 grid gap-8 lg:grid-cols-2">
            <div className="border border-[var(--ink-line)] bg-black/20 p-4 sm:p-5">
              <div className="mb-3 flex items-center justify-between gap-2">
                <h3 className="font-[family-name:var(--font-display)] text-lg">
                  Invented embedding space
                </h3>
                <Badge
                  variant="outline"
                  className="rounded-none border-[var(--ink-line)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-faint)]"
                >
                  PCA · 2D
                </Badge>
              </div>
              <p className="mb-4 text-sm text-[var(--ink-mute)]">
                Color = true cluster. Tokens with the same slot share the global
                diagonal code across clusters.
              </p>
              <EmbeddingScatter
                points={results.points}
                highlightCluster={clusterFilter}
              />
            </div>

            <div className="border border-[var(--ink-line)] bg-black/20 p-4 sm:p-5">
              <h3 className="font-[family-name:var(--font-display)] text-lg">
                Training curve
              </h3>
              <p className="mb-4 mt-1 text-sm text-[var(--ink-mute)]">
                Stage 1 invents embeddings. Stage 2 feeds them into a tiny
                causal transformer.
              </p>
              <TrainingChart history={results.history} />
            </div>
          </div>

          <div className="mt-8 border border-[var(--ink-line)] bg-black/20 p-4 sm:p-6">
            <SlotTable results={results} selectedCluster={clusterFilter} />
          </div>
        </section>

        <section className="mx-auto max-w-6xl border-t border-[var(--ink-line)] px-5 py-16 sm:px-8 sm:py-20">
          <h2 className="font-[family-name:var(--font-display)] text-3xl">
            Why not a pretrained model?
          </h2>
          <div className="mt-6 grid gap-4 md:grid-cols-3">
            <Note
              title="Train from scratch"
              body="The discrete cluster + shared-position prior is the invention. A blank encoder learns that geometry cleanly."
            />
            <Note
              title="Pretrained optional"
              body="You could warm-start the front MLP from a frozen encoder, but keep the 5×5 bottleneck and cluster table randomly initialized."
            />
            <Note
              title="Tokenizer becomes clustering"
              body="Instead of BPE IDs, the model assigns (cluster, shared slot). Vocab growth = new clusters, not new free embeddings."
            />
          </div>
          <pre className="mt-10 overflow-x-auto border border-[var(--ink-line)] bg-black/40 p-4 font-mono text-[11px] leading-relaxed text-[var(--mint)] sm:text-xs">
{`e = ClusterEmbed[c] + SharedPositionEmbed[(s,s,s,s,s)]

# same slot code for every cluster
token 0 → (0,0,0,0,0)
token 1 → (1,1,1,1,1)
token 2 → (2,2,2,2,2)`}
          </pre>
          <p className="mt-6 font-mono text-xs text-[var(--ink-faint)]">
            Retrain locally:{" "}
            <code className="text-[var(--ember)]">
              python python/train.py
            </code>
          </p>
        </section>
      </main>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-[var(--ink-line)] bg-black/30 px-3 py-2">
      <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-[var(--ink-faint)]">
        {label}
      </div>
      <div className="mt-1 font-[family-name:var(--font-display)] text-xl text-[var(--ink-foam)]">
        {value}
      </div>
    </div>
  );
}

function FilterChip({
  active,
  onClick,
  label,
  color,
}: {
  active: boolean;
  onClick: () => void;
  label: string;
  color?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={[
        "inline-flex items-center gap-2 border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] transition",
        active
          ? "border-[var(--ember)] bg-[var(--ember)]/15 text-[var(--ember)]"
          : "border-[var(--ink-line)] text-[var(--ink-mute)] hover:border-[var(--ink-mute)]",
      ].join(" ")}
    >
      {color ? (
        <span
          className="h-2 w-2 rounded-full"
          style={{ background: color }}
          aria-hidden
        />
      ) : null}
      {label}
    </button>
  );
}

function Note({ title, body }: { title: string; body: string }) {
  return (
    <div className="border border-[var(--ink-line)] bg-black/20 px-4 py-4">
      <h3 className="font-[family-name:var(--font-display)] text-lg text-[var(--ink-foam)]">
        {title}
      </h3>
      <p className="mt-2 text-sm leading-relaxed text-[var(--ink-mute)]">{body}</p>
    </div>
  );
}
