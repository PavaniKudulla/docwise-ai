import 'vuetify/styles'
import { createVuetify } from 'vuetify'
import { aliases, mdi } from 'vuetify/iconsets/mdi-svg'

export default createVuetify({
  icons: { defaultSet: 'mdi', aliases, sets: { mdi } },
  theme: {
    defaultTheme: 'desk',
    themes: {
      desk: {
        dark: false,
        colors: {
          background: '#e9eeed',
          surface: '#ffffff',
          primary: '#0b5d57',
          error: '#b3261e',
          'on-background': '#17242a',
          'on-surface': '#17242a',
        },
      },
    },
  },
  defaults: {
    VBtn: { rounded: 'lg', style: 'text-transform: none; letter-spacing: 0' },
  },
})
