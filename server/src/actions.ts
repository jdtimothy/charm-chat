// Actions for LFM2 Chat.
//
// The chat itself runs entirely in the Charm's browser (Transformers.js +
// ONNX Runtime, on-device). The server's job is the delivery pattern from
// the LFM2.5 test apps: the page stores each completed exchange and each
// load/voice step log here the moment it happens, and the transcripts are
// read back out of the app's data — the page never posts to chat itself.

import { defineAction, z, type ActionsModule } from "@hatch/space-sdk";
import { asc, desc, eq } from "drizzle-orm";
import * as schema from "./schema";

const exchangeShape = z.object({
  id: z.number(),
  created_at: z.string(),
  session_key: z.string(),
  user_text: z.string(),
  reply_text: z.string(),
  tokens: z.number(),
  tokens_per_sec: z.number(),
  stop_reason: z.string(),
});

const logShape = z.object({
  id: z.number(),
  created_at: z.string(),
  run_key: z.string(),
  step: z.string(),
  status: z.enum(["started", "passed", "failed", "info"]),
  detail: z.string(),
  elapsed_ms: z.number(),
});

type ExchangeRow = typeof schema.exchanges.$inferSelect;
type LogRow = typeof schema.stepLogs.$inferSelect;

function toExchange(row: ExchangeRow): z.infer<typeof exchangeShape> {
  return {
    id: row.id,
    created_at: row.createdAt.toISOString(),
    session_key: row.sessionKey,
    user_text: row.userText,
    reply_text: row.replyText,
    tokens: row.tokens,
    tokens_per_sec: row.tokensPerSec,
    stop_reason: row.stopReason,
  };
}

function toLog(row: LogRow): z.infer<typeof logShape> {
  return {
    id: row.id,
    created_at: row.createdAt.toISOString(),
    run_key: row.runKey,
    step: row.step,
    status: row.status,
    detail: row.detail,
    elapsed_ms: row.elapsedMs,
  };
}

const storedResponse = z.object({ id: z.number(), stored: z.literal(true) });

/* ---- settings ----
   The user's generation settings, persisted server-side (single row,
   id = 1) so they survive reloads and can be read back from the app's
   data. The value sets are the Settings panel's presets; anything
   outside them is rejected. Top-p (0.9) and repetition penalty (1.15)
   are NOT settings — they stay fixed in the client generation call. */
const settingsShape = z.object({
  context_tokens: z.union([z.literal(2048), z.literal(4062), z.literal(8192), z.literal(16384)]),
  max_new_tokens: z.union([z.literal(256), z.literal(512), z.literal(1024), z.literal(2048)]),
  temperature: z.union([z.literal(0.3), z.literal(0.7), z.literal(1)]),
  starter_prompts: z.boolean(),
});

type SettingsValues = z.infer<typeof settingsShape>;

/* The working tested configuration — what a fresh install (no settings
   row yet) reports, and what the panel's Reset button restores. */
const DEFAULT_SETTINGS: SettingsValues = {
  context_tokens: 4062,
  max_new_tokens: 1024,
  temperature: 0.7,
  starter_prompts: true,
};

export const Actions = {
  getSettings: defineAction({
    description:
      "Returns the user's saved generation settings (context length, response length, temperature, starter-prompts toggle); when nothing has been saved yet, returns the tested defaults (4062 / 1024 / 0.7 / on).",
    request: z.object({}),
    response: settingsShape,
    async handler(ctx): Promise<SettingsValues> {
      const db = ctx.db<typeof schema>();
      const [row] = await db
        .select()
        .from(schema.settings)
        .where(eq(schema.settings.id, 1))
        .limit(1);
      if (!row) return { ...DEFAULT_SETTINGS };
      /* The stored numbers are plain DB values; narrow them back to
         the preset sets, falling back to the defaults if a stored
         value is somehow outside them. */
      const parsed = settingsShape.safeParse({
        context_tokens: row.contextTokens,
        max_new_tokens: row.maxNewTokens,
        temperature: row.temperature,
        starter_prompts: row.starterPrompts,
      });
      return parsed.success ? parsed.data : { ...DEFAULT_SETTINGS };
    },
  }),

  saveSettings: defineAction({
    description:
      "Saves the user's generation settings (context length, response length, temperature, starter-prompts toggle) so they persist across opens and take effect on the next message sent.",
    request: settingsShape,
    response: settingsShape,
    async handler(ctx, args): Promise<SettingsValues> {
      const db = ctx.db<typeof schema>();
      const values = {
        id: 1,
        contextTokens: args.context_tokens,
        maxNewTokens: args.max_new_tokens,
        temperature: args.temperature,
        starterPrompts: args.starter_prompts,
        updatedAt: new Date(),
      };
      await db
        .insert(schema.settings)
        .values(values)
        .onConflictDoUpdate({ target: schema.settings.id, set: values });
      ctx.invalidateQueries();
      return { ...args };
    },
  }),

  storeExchange: defineAction({
    description:
      "Stores one completed chat exchange (the user's message, the model's raw reply as generated on-device, token count, speed, and stop reason); called by the page the moment a reply finishes.",
    request: z.object({
      session_key: z.string().min(1).max(100),
      user_text: z.string().min(1).max(2000),
      reply_text: z.string().max(16000),
      tokens: z.number().int().nonnegative(),
      tokens_per_sec: z.number().nonnegative(),
      stop_reason: z.string().min(1).max(300),
    }),
    response: storedResponse,
    async handler(ctx, args): Promise<z.infer<typeof storedResponse>> {
      const db = ctx.db<typeof schema>();
      const [inserted] = await db
        .insert(schema.exchanges)
        .values({
          sessionKey: args.session_key,
          userText: args.user_text,
          replyText: args.reply_text,
          tokens: args.tokens,
          tokensPerSec: args.tokens_per_sec,
          stopReason: args.stop_reason,
        })
        .returning();
      if (!inserted) {
        throw new Error("storeExchange: insert returned no rows");
      }
      ctx.invalidateQueries();
      return { id: inserted.id, stored: true };
    },
  }),

  listExchanges: defineAction({
    description:
      "Lists stored chat exchanges, newest first — the full transcript of what was said to the on-device model and what it answered.",
    request: z.object({
      limit: z.number().int().positive().max(100).default(50),
    }),
    response: z.object({ exchanges: z.array(exchangeShape) }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const rows = await db
        .select()
        .from(schema.exchanges)
        .orderBy(desc(schema.exchanges.id))
        .limit(args.limit);
      return { exchanges: rows.map(toExchange) };
    },
  }),

  logStep: defineAction({
    description:
      "Stores one step log entry for an app session (model load steps: step id, started/passed/failed/info status, detail, elapsed ms); called by the page at each step so a broken load shows exactly which step failed.",
    request: z.object({
      run_key: z.string().min(1).max(100),
      step: z.string().min(1).max(60),
      status: z.enum(["started", "passed", "failed", "info"]),
      detail: z.string().max(900),
      elapsed_ms: z.number().nonnegative(),
    }),
    response: storedResponse,
    async handler(ctx, args): Promise<z.infer<typeof storedResponse>> {
      const db = ctx.db<typeof schema>();
      const [inserted] = await db
        .insert(schema.stepLogs)
        .values({
          runKey: args.run_key,
          step: args.step,
          status: args.status,
          detail: args.detail,
          elapsedMs: args.elapsed_ms,
        })
        .returning();
      if (!inserted) {
        throw new Error("logStep: insert returned no rows");
      }
      return { id: inserted.id, stored: true };
    },
  }),

  getSessionLogs: defineAction({
    description:
      "Returns the step log entries for one app session (by run_key), oldest first, each with its server timestamp and status.",
    request: z.object({
      run_key: z.string().min(1).max(100),
    }),
    response: z.object({ logs: z.array(logShape) }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const rows = await db
        .select()
        .from(schema.stepLogs)
        .where(eq(schema.stepLogs.runKey, args.run_key))
        .orderBy(asc(schema.stepLogs.id))
        .limit(300);
      return { logs: rows.map(toLog) };
    },
  }),

  getLatestLogs: defineAction({
    description:
      "Returns the step log entries of the most recent app session that logged anything, oldest first, with the session's key — for reading back how the last open went (load steps).",
    request: z.object({}),
    response: z.object({ run_key: z.string().nullable(), logs: z.array(logShape) }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const [latest] = await db
        .select()
        .from(schema.stepLogs)
        .orderBy(desc(schema.stepLogs.id))
        .limit(1);
      if (!latest) return { run_key: null, logs: [] };
      const rows = await db
        .select()
        .from(schema.stepLogs)
        .where(eq(schema.stepLogs.runKey, latest.runKey))
        .orderBy(asc(schema.stepLogs.id))
        .limit(300);
      return { run_key: latest.runKey, logs: rows.map(toLog) };
    },
  }),
} satisfies ActionsModule;
