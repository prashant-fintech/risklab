import Link from "next/link"
import { cn } from "@/lib/utils"
import { buttonVariants } from "@/components/ui/button-variants"
import type { VariantProps } from "class-variance-authority"

type LinkButtonProps = {
  href: string
  children: React.ReactNode
  className?: string
} & VariantProps<typeof buttonVariants>

export function LinkButton({
  href,
  children,
  className,
  variant = "default",
  size = "default",
}: LinkButtonProps) {
  return (
    <Link href={href} className={cn(buttonVariants({ variant, size }), className)}>
      {children}
    </Link>
  )
}
