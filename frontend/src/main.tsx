import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "ol/ol.css";
import "bootstrap-icons/font/bootstrap-icons.min.css";
import "./styles.css";
import "./studio.css";
import { App } from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
