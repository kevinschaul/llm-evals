import { createRoot } from "react-dom/client";
import Chart from "./components/Chart/index.js";

createRoot(document.getElementById("root")).render(
  <div style={{ width: 698, height: 276 }}>
    <Chart />
  </div>,
);
