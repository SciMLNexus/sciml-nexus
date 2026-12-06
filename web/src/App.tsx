import React, { useEffect, useState } from "react";
import { Settings, FlaskConical } from "lucide-react";
import { apiFetch, type ModelSummary } from "./lib/api";
import { CatalogScreen } from "./screens/CatalogScreen";
import { ModelScreen } from "./screens/ModelScreen";
import { CompareScreen } from "./screens/CompareScreen";
import { UsageKeysScreen } from "./screens/UsageKeysScreen";
import { BillingScreen } from "./screens/BillingScreen";
import { AdminScreen } from "./screens/AdminScreen";
import { SettingsModal } from "./screens/SettingsModal";

type Screen = "catalog" | "model" | "compare" | "usage" | "billing" | "admin";

export const App: React.FC = () => {
  const [screen, setScreen] = useState<Screen>("catalog");
  const [selectedModelId, setSelectedModelId] = useState<string>("001");
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [theme, setTheme] = useState<"light" | "dark">(
    () => (localStorage.getItem("sciml_theme") as "light" | "dark") || "light"
  );
  const [settingsOpen, setSettingsOpen] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("sciml_theme", theme);
  }, [theme]);

  useEffect(() => {
    apiFetch<{ models: ModelSummary[] }>("/v1/models")
      .then((res) => setModels(res.models))
      .catch(() => setModels([]))
      .finally(() => setLoading(false));
  }, []);

  const navItems: { id: Screen; label: string }[] = [
    { id: "catalog", label: "Catalog" },
    { id: "compare", label: "Compare" },
    { id: "usage", label: "Usage & Keys" },
    { id: "billing", label: "Billing & Plan" },
    { id: "admin", label: "Admin" }
  ];

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 backdrop-blur-md bg-[var(--bg)]/90 border-b border-[var(--border)]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => setScreen("catalog")}
            className="inline-flex items-center gap-2.5 font-extrabold text-lg tracking-tight"
          >
            <span className="w-8 h-8 nexi-pill bg-[var(--primary)] text-[var(--primary-ink)] inline-flex items-center justify-center">
              <FlaskConical className="w-4 h-4" />
            </span>
            <span>sciml-nexus</span>
          </button>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
            {navItems.map((n) => (
              <button
                key={n.id}
                type="button"
                onClick={() => setScreen(n.id)}
                className={`px-4 py-1.5 text-sm font-semibold nexi-pill transition ${
                  screen === n.id || (screen === "model" && n.id === "catalog")
                    ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {n.label}
              </button>
            ))}
          </nav>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open Settings"
            className="inline-flex items-center gap-2 px-3.5 py-1.5 text-xs font-semibold nexi-pill bg-[var(--surface)] border border-[var(--border)]"
          >
            <Settings className="w-4 h-4" />
            <span>Settings</span>
          </button>
        </div>

        {/* Mobile nav */}
        <div className="md:hidden flex overflow-x-auto gap-1 px-4 pb-2">
          {navItems.map((n) => (
            <button
              key={n.id}
              type="button"
              onClick={() => setScreen(n.id)}
              className={`px-3 py-1 text-xs font-semibold nexi-pill shrink-0 ${
                screen === n.id
                  ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                  : "bg-[var(--surface-subtle)]"
              }`}
            >
              {n.label}
            </button>
          ))}
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {screen === "catalog" && (
          <CatalogScreen
            models={models}
            loading={loading}
            onSelectModel={(id) => {
              setSelectedModelId(id);
              setScreen("model");
            }}
          />
        )}
        {screen === "model" && (
          <ModelScreen modelId={selectedModelId} onBack={() => setScreen("catalog")} />
        )}
        {screen === "compare" && <CompareScreen models={models} />}
        {screen === "usage" && <UsageKeysScreen />}
        {screen === "billing" && <BillingScreen />}
        {screen === "admin" && <AdminScreen />}
      </main>

      <SettingsModal
        open={settingsOpen}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
};

export default App;
