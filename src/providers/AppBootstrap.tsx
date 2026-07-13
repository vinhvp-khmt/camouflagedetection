import { useEffect } from 'react'
import { i18n } from '@/i18n'
import { useAppStore } from '@/store/useAppStore'

export function AppBootstrap() {
  const theme = useAppStore((s) => s.theme)
  const language = useAppStore((s) => s.language)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark')
  }, [theme])

  useEffect(() => {
    void i18n.changeLanguage(language)
  }, [language])

  return null
}

