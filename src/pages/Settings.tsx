import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { z } from 'zod'

import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useAppStore, type AppLanguage } from '@/store/useAppStore'

const profileSchema = z.object({
  name: z.string().min(2),
  email: z.string().email(),
})

export function SettingsPage() {
  const { t } = useTranslation()
  const theme = useAppStore((s) => s.theme)
  const toggleTheme = useAppStore((s) => s.toggleTheme)
  const language = useAppStore((s) => s.language)
  const setLanguage = useAppStore((s) => s.setLanguage)

  const [name, setName] = useState('Vinh')
  const [email, setEmail] = useState('vinh@example.com')
  const [result, setResult] = useState<string | null>(null)

  const languageLabel = useMemo(() => {
    return language === 'vi' ? t('vietnamese') : t('english')
  }, [language, t])

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-28 pt-8">
      <h2 className="text-xl font-semibold tracking-tight">{t('settings')}</h2>

      <div className="mt-6 space-y-6">
        <section className="rounded-xl border bg-card/60 p-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm font-medium">{t('darkMode')}</div>
              <div className="text-xs text-muted-foreground">{t('theme')}</div>
            </div>
            <Switch checked={theme === 'dark'} onCheckedChange={() => toggleTheme()} />
          </div>
        </section>

        <section className="rounded-xl border bg-card/60 p-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm font-medium">{t('language')}</div>
              <div className="text-xs text-muted-foreground">{languageLabel}</div>
            </div>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="outline">{languageLabel}</Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuLabel>{t('language')}</DropdownMenuLabel>
                <DropdownMenuSeparator />
                <DropdownMenuRadioGroup
                  value={language}
                  onValueChange={(v) => setLanguage(v as AppLanguage)}
                >
                  <DropdownMenuRadioItem value="vi">{t('vietnamese')}</DropdownMenuRadioItem>
                  <DropdownMenuRadioItem value="en">{t('english')}</DropdownMenuRadioItem>
                </DropdownMenuRadioGroup>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </section>

        <section className="rounded-xl border bg-card/60 p-4">
          <div className="text-sm font-medium">{t('zodTitle')}</div>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <label className="grid gap-1 text-sm">
              <span className="text-muted-foreground">{t('zodName')}</span>
              <input
                className="h-10 rounded-md border bg-background px-3 text-sm outline-none ring-offset-background focus-visible:ring-1 focus-visible:ring-ring"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <label className="grid gap-1 text-sm">
              <span className="text-muted-foreground">{t('zodEmail')}</span>
              <input
                className="h-10 rounded-md border bg-background px-3 text-sm outline-none ring-offset-background focus-visible:ring-1 focus-visible:ring-ring"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </label>
          </div>
          <div className="mt-3 flex items-center justify-between gap-3">
            <Button
              onClick={() => {
                const parsed = profileSchema.safeParse({ name, email })
                setResult(parsed.success ? t('zodOk') : parsed.error.issues[0]?.message ?? 'Invalid')
              }}
            >
              {t('zodSubmit')}
            </Button>
            {result && <div className="text-sm text-muted-foreground">{result}</div>}
          </div>
        </section>
      </div>
    </div>
  )
}
