import {themes} from 'prism-react-renderer';

/** @type {import('@docusaurus/types').Config} */
export default {
  title: 'LLM Gateway',
  tagline: '검색어와 공고 임베딩, Codex 응답 생성 API 사용법',
  url: 'https://llm-gateway.pydemia.ai',
  baseUrl: '/docs/',
  trailingSlash: true,
  favicon: 'img/gateway.svg',
  i18n: {defaultLocale: 'ko', locales: ['ko']},
  onBrokenLinks: 'throw',
  presets: [
    ['classic', {
      docs: {routeBasePath: '/', sidebarPath: './sidebars.js'},
      blog: false,
      pages: false,
      theme: {customCss: './src/css/custom.css'},
    }],
  ],
  themeConfig: {
    navbar: {
      title: 'LLM Gateway',
      logo: {alt: '', src: 'img/gateway.svg'},
      items: [
        {href: 'https://jobs.pydemia.ai/', label: '채용 공고 아카이브', position: 'right'},
        {href: 'https://lightrag.jobs.pydemia.ai/webui/', label: '채용 공고 LightRAG', position: 'right'},
      ],
    },
    prism: {
      theme: themes.github,
      darkTheme: themes.vsDark,
      additionalLanguages: ['bash', 'python'],
    },
  },
};
