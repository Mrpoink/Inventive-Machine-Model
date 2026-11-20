import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Prevent Next.js from rewriting AGENTS.md on every `next dev`
  // @ts-expect-error agentRules is supported by this Next build
  agentRules: false,
};

export default nextConfig;
