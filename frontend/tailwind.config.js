/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        space: {
          950: '#030712',
          900: '#070C18',
          850: '#0B1124',
          800: '#0F172A',
          750: '#15203B',
          700: '#1E293B',
          600: '#334155',
          500: '#475569',
        },
        transit: {
          cyan: '#06B6D4',
          sky: '#38BDF8',
          teal: '#14B8A6',
          amber: '#F59E0B',
          rose: '#F43F5E',
          purple: '#A855F7',
          blue: '#3B82F6',
        }
      },
      fontFamily: {
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
        sans: ['"Inter"', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
      boxShadow: {
        'glow-cyan': '0 0 20px -3px rgba(6, 182, 212, 0.25)',
        'glow-sky': '0 0 25px -5px rgba(56, 189, 248, 0.3)',
        'glow-amber': '0 0 20px -3px rgba(245, 158, 11, 0.25)',
      }
    },
  },
  plugins: [],
}
