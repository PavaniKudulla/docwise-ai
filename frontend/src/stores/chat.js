import { defineStore } from 'pinia'
import { ref } from 'vue'
import { askQuestion } from '../api'
import { useDocumentsStore } from './documents'

export const useChatStore = defineStore('chat', () => {
  const messages = ref([])
  const busy = ref(false)
  const openSource = ref(null) // { messageId, number, source }

  function showSource(message, number) {
    openSource.value = { messageId: message.id, number, source: message.result.sources[number - 1] }
  }

  // Show a related picture in the same place as a text source.
  function showPicture(message, picture) {
    const source = { ...picture, picture_id: picture.id, heading: '', text: '', highlight: '' }
    openSource.value = { messageId: message.id, number: 0, source }
  }

  function showClosest(message) {
    openSource.value = { messageId: message.id, number: 0, source: message.result.closest }
  }

  async function ask(question) {
    const { selected, canAsk } = useDocumentsStore()
    if (busy.value || !canAsk) return
    busy.value = true
    openSource.value = null
    // Earlier answers, so a follow-up such as "What about its price?" can be understood.
    const history = messages.value
      .filter((m) => m.result?.found)
      .slice(-3)
      .map((m) => ({ question: m.question, answer: m.result.answer.slice(0, 1000) }))
    messages.value.push({ id: Date.now(), question, step: '', draft: '', result: null, error: '' })
    const message = messages.value.at(-1)
    try {
      message.result = await askQuestion(question, [...selected], history, (event) => {
        if (event.type === 'step') message.step = event.text
        else message.draft += event.text
      })
    } catch (e) {
      message.error = e.message
    } finally {
      busy.value = false
    }
    return message
  }

  return { messages, busy, openSource, ask, showSource, showPicture, showClosest }
})
