import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'

const resources = {
  vi: {
    translation: {
      appName: 'Ứng dụng mẫu',
      home: 'Trang chủ',
      search: 'Tìm kiếm',
      settings: 'Cài đặt',
      theme: 'Giao diện',
      darkMode: 'Chế độ tối',
      language: 'Ngôn ngữ',
      vietnamese: 'Tiếng Việt',
      english: 'English',
      queryTitle: 'React Query demo',
      queryButton: 'Tải lại',
      zodTitle: 'Zod demo',
      zodName: 'Tên',
      zodEmail: 'Email',
      zodSubmit: 'Kiểm tra',
      zodOk: 'Hợp lệ',
    },
  },
  en: {
    translation: {
      appName: 'Sample app',
      home: 'Home',
      search: 'Search',
      settings: 'Settings',
      theme: 'Theme',
      darkMode: 'Dark mode',
      language: 'Language',
      vietnamese: 'Vietnamese',
      english: 'English',
      queryTitle: 'React Query demo',
      queryButton: 'Refetch',
      zodTitle: 'Zod demo',
      zodName: 'Name',
      zodEmail: 'Email',
      zodSubmit: 'Validate',
      zodOk: 'Valid',
    },
  },
} as const

void i18n.use(initReactI18next).init({
  resources,
  lng: 'vi',
  fallbackLng: 'vi',
  interpolation: {
    escapeValue: false,
  },
})

export { i18n }

