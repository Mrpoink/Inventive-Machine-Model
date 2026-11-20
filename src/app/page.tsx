import { readFile } from "node:fs/promises";
import path from "node:path";

import { DemoApp } from "@/components/demo/demo-app";
import type { Results } from "@/lib/results";

async function loadResults(): Promise<Results> {
  const file = path.join(process.cwd(), "public", "data", "results.json");
  const raw = await readFile(file, "utf8");
  return JSON.parse(raw) as Results;
}

export default async function Home() {
  const results = await loadResults();
  return <DemoApp results={results} />;
}
