export type DestinationId = 'device' | 'live' | 'translate' | 'about' | 'shop'

export const destinations = [
  { id: 'device', label: 'DEVICE', glyph: '▦' },
  { id: 'live', label: 'LIVE 3D', glyph: '◉' },
  { id: 'translate', label: 'TRANSLATE', glyph: '⇄' },
  { id: 'about', label: 'ABOUT US', glyph: '◌' },
  { id: 'shop', label: 'SHOP', glyph: '▱' },
] as const satisfies readonly { id: DestinationId; label: string; glyph: string }[]

type EditorialSection = { title: string; body: string }
type PageCopy = {
  title: string
  subtitle: string
  description: string
  sections?: readonly EditorialSection[]
  product?: { name: string; description: string; status: string }
}

export const pageCopy: Record<DestinationId, PageCopy> = {
  device: {
    title: 'Device',
    subtitle: 'The NERVA wearable, at a glance.',
    description: 'Glove and sensor status will appear here when a device is connected.',
  },
  live: {
    title: 'Live 3D',
    subtitle: 'A three-dimensional view of the hand.',
    description: 'Demonstration mode · live sensor data is not connected.',
  },
  translate: {
    title: 'Translate',
    subtitle: 'Gesture interpretation, made visible.',
    description: 'Waiting for a gesture · demonstration mode, offline.',
  },
  about: {
    title: 'About NERVA',
    subtitle: 'Technology that brings human communication closer.',
    description: 'NERVA is a wearable technology project exploring how hand gestures can support more accessible communication.',
    sections: [
      {
        title: 'Our Vision',
        body: 'We aim to develop a wearable interface that interprets hand gestures and helps make communication more accessible.',
      },
      {
        title: 'The Technology',
        body: 'The project explores hand gesture recognition, wearable technology, Electrical Impedance Tomography (EIT), and real-time gesture interpretation.',
      },
      {
        title: 'Our Mission',
        body: 'To explore thoughtful, human-centered tools that can help bring people closer through more accessible communication.',
      },
    ],
  },
  shop: {
    title: 'NERVA Shop',
    subtitle: 'Explore the technology behind a more connected world.',
    description: 'A first look at the NERVA wearable concept and the ideas behind it.',
    sections: [
      {
        title: 'Wearable design',
        body: 'A wrist-worn concept designed around a clear, gesture-led interface.',
      },
      {
        title: 'Technology concept',
        body: 'An exploration of wearable sensing and real-time gesture interpretation.',
      },
    ],
    product: {
      name: 'NERVA Wearable',
      description: 'A wearable gesture-interpretation concept, currently presented for exploration.',
      status: 'Coming Soon',
    },
  },
}

export const interfaceCopy = {
  navigation: 'Main navigation',
  back: 'Back',
  liveHint: 'Please keep your hand in this position',
  shopShowcase: 'Product concept',
} as const
