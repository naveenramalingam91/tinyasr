import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { App } from "./App";
import { HudPill } from "./HudPill";

const isHud = window.location.hash === "#hud";

createRoot(document.getElementById("root")!).render(
  <StrictMode>{isHud ? <HudPill /> : <App />}</StrictMode>,
);
