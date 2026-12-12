CREATE TABLE settings (
  id INTEGER PRIMARY KEY,
  context_tokens INTEGER NOT NULL,
  max_new_tokens INTEGER NOT NULL,
  temperature REAL NOT NULL,
  starter_prompts INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
