import styled from 'styled-components'

export const StyledHeroCard = styled.div`
  position: relative;
  border-radius: 24px;
  padding: 20px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.16);

  &:before {
    content: '';
    position: absolute;
    inset: -120px;
    background: radial-gradient(
        circle at 20% 20%,
        rgba(99, 102, 241, 0.35),
        transparent 60%
      ),
      radial-gradient(circle at 80% 30%, rgba(236, 72, 153, 0.25), transparent 55%);
    transform: rotate(12deg);
    pointer-events: none;
  }

  > * {
    position: relative;
    z-index: 1;
  }
`

