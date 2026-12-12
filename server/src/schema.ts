// Drizzle schema for LFM2 Chat.
//
// Three tables:
//   exchanges — one row per completed chat exchange (the user's message and
//     the model's raw reply, exactly as generated on-device), so the main
//     agent can pull transcripts out of the app's data.
//   step_logs — one row per load step the page reports while it runs
//     (same delivery pattern as the LFM2.5 test apps), so a broken load
//     is visible server-side.
//   settings — a single row (id = 1) holding the user's generation
//     settings from the Settings panel: context length, response length,
//     temperature, and the starter-prompts toggle. Absent row = the
//     tested defaults.

import { integer, real, sqliteTable, text } from "drizzle-orm/sqlite-core";

export const exchanges = sqliteTable("exchanges", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  sessionKey: text("session_key").notNull(),
  userText: text("user_text").notNull(),
  replyText: text("reply_text").notNull(),
  tokens: integer("tokens").notNull(),
  tokensPerSec: real("tokens_per_sec").notNull(),
  stopReason: text("stop_reason").notNull(),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

export const settings = sqliteTable("settings", {
  id: integer("id").primaryKey(),
  contextTokens: integer("context_tokens").notNull(),
  maxNewTokens: integer("max_new_tokens").notNull(),
  temperature: real("temperature").notNull(),
  starterPrompts: integer("starter_prompts", { mode: "boolean" }).notNull(),
  updatedAt: integer("updated_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

export const stepLogs = sqliteTable("step_logs", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  runKey: text("run_key").notNull(),
  step: text("step").notNull(),
  status: text("status", { enum: ["started", "passed", "failed", "info"] }).notNull(),
  detail: text("detail").notNull(),
  elapsedMs: integer("elapsed_ms").notNull(),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});
