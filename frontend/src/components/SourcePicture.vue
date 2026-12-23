<script setup>
import { onBeforeUnmount, ref, watch } from 'vue'
import { getPicture } from '../api'

const props = defineProps({ id: { type: String, required: true }, alt: { type: String, required: true } })
const url = ref('')

function release() {
  if (url.value) URL.revokeObjectURL(url.value)
  url.value = ''
}
// Pictures are private, so they are fetched with the workspace id.
watch(() => props.id, async (id) => {
  release()
  const blob = await getPicture(id).catch(() => null)
  if (blob && id === props.id) url.value = URL.createObjectURL(blob)
}, { immediate: true })
onBeforeUnmount(release)
</script>

<template>
  <img v-if="url" :src="url" :alt="alt" />
</template>

<style scoped>
img { display: block; max-width: 100%; }
</style>
