/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: { ink: "#18221d", moss: "#365b49", lime: "#d7ed75", paper: "#f4f2ea" },
      fontFamily: { display: ["Georgia", "serif"], sans: ["Trebuchet MS", "sans-serif"] },
    },
  },
  plugins: [],
};
