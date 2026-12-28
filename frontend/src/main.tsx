import "@fontsource-variable/ibm-plex-sans";
import "./styles.css";
import { Activity, Gauge, LayoutDashboard, ListFilter, MessageSquareText, Moon, ScanLine, ShieldCheck, Sun } from "lucide-react";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Health, useApi } from "./api";
import { AssistantPage } from "./assistant";
import { ModelsPage } from "./models";
import { OverviewPage, TrendsPage } from "./overview";
import { ScorePage, TransactionPage, TransactionsPage } from "./transactions";
import { Notice, Page } from "./ui";

const NAV = [["/", "Overview", LayoutDashboard], ["/transactions", "Transactions", ListFilter], ["/trends", "Trends", Activity],
  ["/models", "Model performance", Gauge], ["/assistant", "Assistant", MessageSquareText], ["/score", "Score a payment", ScanLine]] as const;

function App() {
  const [dark, setDark] = useState(() => (localStorage.getItem("theme") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark");
  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; localStorage.setItem("theme", dark ? "dark" : "light"); }, [dark]);
  const { data: h, error } = useApi<Health>("/health");
  const { pathname } = useLocation();
  useEffect(() => scrollTo(0, 0), [pathname]);
  const down = error ? `The API is not reachable: ${error}` : h && h.status !== "ready" ? `The platform is not built yet: ${h.detail}` : "";
  return <div className="shell">
    <nav className="nav" aria-label="Main"><div className="brand"><ShieldCheck size={21} aria-hidden /><span>FraudShield</span></div>
      {NAV.map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === "/"}><Icon size={16} aria-hidden />{label}</NavLink>)}
      <div className="foot"><span className="hide">Demonstration on simulated data. Scores are predictions, not confirmed fraud.</span>
        <button className="btn" onClick={() => setDark(!dark)}>{dark ? <Sun size={14} aria-hidden /> : <Moon size={14} aria-hidden />}{dark ? "Light" : "Dark"}</button></div>
    </nav>
    <main>{down ? <Notice>{down}</Notice> : <Routes>
      <Route path="/" element={<OverviewPage />} /><Route path="/transactions" element={<TransactionsPage />} /><Route path="/transactions/:id" element={<TransactionPage />} />
      <Route path="/trends" element={<TrendsPage />} /><Route path="/models" element={<ModelsPage />} /><Route path="/assistant" element={<AssistantPage />} /><Route path="/score" element={<ScorePage />} />
      <Route path="*" element={<Page title="Page not found"><p>Use the menu to go back to a page that exists.</p></Page>} />
    </Routes>}</main>
  </div>;
}

createRoot(document.getElementById("root")!).render(<StrictMode><BrowserRouter><App /></BrowserRouter></StrictMode>);
