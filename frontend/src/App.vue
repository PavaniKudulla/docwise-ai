<script setup>
import { mdiFileDocumentMultipleOutline } from '@mdi/js'
import { nextTick, onMounted, ref } from 'vue'
import { useDisplay } from 'vuetify'
import AnswerBlock from './components/AnswerBlock.vue'
import DocumentPanel from './components/DocumentPanel.vue'
import QuestionBox from './components/QuestionBox.vue'
import SourceView from './components/SourceView.vue'
import StarterQuestions from './components/StarterQuestions.vue'
import { useChatStore } from './stores/chat'
import { useDocumentsStore } from './stores/documents'

const { mdAndUp, lgAndUp } = useDisplay()
const documents = useDocumentsStore()
const chat = useChatStore()
const drawer = ref(null)
const end = ref(null)

onMounted(documents.load)

async function scrollToEnd() {
  await nextTick()
  end.value?.scrollIntoView({ block: 'end' })
}
async function ask(question) {
  const answer = chat.ask(question)
  scrollToEnd()
  const message = await answer
  // On a wide screen there is room to show the proof straight away.
  if (message?.result?.sources.length && lgAndUp.value) chat.showSource(message, 1)
  scrollToEnd()
}
</script>

<template>
  <v-app>
    <v-app-bar flat color="background" height="60">
      <v-btn v-if="!mdAndUp" :icon="mdiFileDocumentMultipleOutline" aria-label="Show documents" @click="drawer = !drawer" />
      <v-app-bar-title><span class="brand">Answer Desk</span></v-app-bar-title>
      <span class="mode">{{ documents.status.ai ? 'AI answers' : 'Quote mode' }}</span>
    </v-app-bar>

    <v-navigation-drawer v-model="drawer" width="300" :permanent="mdAndUp" border="0">
      <DocumentPanel />
    </v-navigation-drawer>

    <v-navigation-drawer v-if="lgAndUp && chat.openSource" location="right" width="380" permanent border="0">
      <SourceView :source="chat.openSource.source" @close="chat.openSource = null" />
    </v-navigation-drawer>
    <v-bottom-sheet v-else-if="!lgAndUp" :model-value="!!chat.openSource" @update:model-value="chat.openSource = null">
      <v-card rounded="t-xl"><SourceView v-if="chat.openSource" :source="chat.openSource.source" @close="chat.openSource = null" /></v-card>
    </v-bottom-sheet>

    <v-main>
      <div class="column">
        <StarterQuestions v-if="!chat.messages.length" :show-samples="documents.samplesSelected" @ask="ask" />
        <div v-else class="answers">
          <AnswerBlock v-for="m in chat.messages" :key="m.id" :message="m"
            :open-number="chat.openSource?.messageId === m.id ? chat.openSource.number : 0" @open="chat.showSource(m, $event)" @picture="chat.showPicture(m, $event)" @closest="chat.showClosest(m)" />
        </div>
        <div class="ask"><QuestionBox :busy="chat.busy" :disabled="!documents.canAsk" @ask="ask" /></div>
        <div ref="end" />
      </div>
    </v-main>
  </v-app>
</template>

<style scoped>
.brand { font-weight: 700; font-size: 1.15rem; }
.mode { color: var(--muted); padding-right: 20px; font-size: 0.95rem; }
.column { max-width: 760px; min-height: calc(100dvh - 60px); margin: 0 auto; padding: 0 20px; display: flex; flex-direction: column; }
.answers { flex: 1; }
.ask { position: sticky; bottom: 0; padding: 12px 0 20px; background: rgb(var(--v-theme-background)); }
</style>
