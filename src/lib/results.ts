export type TokenPoint = {
  token_id: number;
  true_cluster: number;
  true_slot: number;
  canonical_code: number[];
  pred_cluster: number;
  pred_code: number[];
  pred_slot: number | null;
  on_diagonal: boolean;
  embedding: number[];
  x: number;
  y: number;
};

export type TrainRow = {
  step: number;
  phase: "encoder" | "transformer";
  loss: number;
  token_acc: number;
  temperature: number;
};

export type Results = {
  answer: {
    can_create_own_embeddings: boolean;
    summary: string;
    caveats: string[];
  };
  config: {
    n_clusters: number;
    n_slots: number;
    n_axes: number;
    n_options: number;
    embed_dim: number;
    feature_dim: number;
    n_tokens: number;
    encoder_steps: number;
    lm_epochs: number;
  };
  metrics: {
    cluster_accuracy: number;
    slot_accuracy: number;
    diagonal_rate: number;
    transformer_next_token_accuracy: number;
  };
  history: TrainRow[];
  points: TokenPoint[];
  shared_slots: { slot: number; code: number[]; x: number; y: number }[];
  cluster_centers: { cluster: number; x: number; y: number }[];
  architecture: {
    flow: string[];
    canonical_slot_codes: Record<string, number[]>;
  };
};

export const CLUSTER_COLORS = [
  "#0f766e",
  "#b45309",
  "#1d4ed8",
  "#be123c",
  "#7c3aed",
  "#15803d",
  "#c2410c",
  "#0369a1",
];

export function pct(n: number): string {
  return `${(n * 100).toFixed(1)}%`;
}
