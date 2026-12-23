<script setup>
import { mdiArrowUp } from '@mdi/js'
import { ref } from 'vue'

const props = defineProps({ busy: Boolean, disabled: Boolean })
const emit = defineEmits(['ask'])
const text = ref('')

function submit() {
  const question = text.value.trim()
  if (question.length < 3 || props.busy || props.disabled) return
  emit('ask', question)
  text.value = ''
}
</script>

<template>
  <form @submit.prevent="submit">
    <v-textarea v-model="text" :label="disabled ? 'Select a document that is ready' : 'Ask a question'" :disabled="disabled"
      rows="1" max-rows="5" auto-grow maxlength="500" variant="solo" flat rounded="lg" hide-details bg-color="surface"
      @keydown.enter.exact="(e) => { if (!e.isComposing) { e.preventDefault(); submit() } }">
      <template #append-inner>
        <v-btn type="submit" :icon="mdiArrowUp" color="primary" size="small" flat aria-label="Send question"
          :loading="busy" :disabled="disabled || text.trim().length < 3" />
      </template>
    </v-textarea>
  </form>
</template>
