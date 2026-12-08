/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        yes: { DEFAULT: "#00C853", soft: "#00C85322" },
        no: { DEFAULT: "#FF5252", soft: "#FF525222" },
      },
    },
  },
  plugins: [],
};
