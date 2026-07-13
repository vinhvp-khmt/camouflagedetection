import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type ThemeMode = 'light' | 'dark'
export type AppLanguage = 'vi' | 'en'

type AppState = {
  theme: ThemeMode
  language: AppLanguage
  setTheme: (theme: ThemeMode) => void
  toggleTheme: () => void
  setLanguage: (language: AppLanguage) => void
}

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      theme: 'light',
      language: 'vi',
      setTheme: (theme) => set({ theme }),
      toggleTheme: () => set({ theme: get().theme === 'dark' ? 'light' : 'dark' }),
      setLanguage: (language) => set({ language }),
    }),
    {
      name: 'app-settings',
      partialize: (state) => ({ theme: state.theme, language: state.language }),
    },
  ),
)

