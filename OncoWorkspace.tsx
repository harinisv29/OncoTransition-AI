import { Slot } from '@radix-ui/react-slot'
import { cva } from 'class-variance-authority'
import { twMerge } from 'tailwind-merge'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useReducedMotion } from 'framer-motion'
import type { ComponentProps } from 'react'

const buttonVariants = cva('onco-button tw:inline-flex tw:items-center tw:justify-center tw:gap-2 tw:focus-visible:outline-2 tw:disabled:opacity-50', {
 variants:{variant:{default:'onco-dark',ghost:'onco-ghost',outline:'onco-outline'}}, defaultVariants:{variant:'default'},
})

export function Button({variant,asChild=false,className,...props}:ComponentProps<'button'>&{variant?:'default'|'ghost'|'outline';asChild?:boolean}){
 const Component=asChild?Slot:'button'
 return <Component className={twMerge(buttonVariants({variant}),className)} {...props}/>
}

export const outcomeNames=['Second-line initiation','Competing mortality','Event-free probability']
const colors=['#518bc9','#a08bc7','#46a0a0']
export function trajectoryLines(curve:number[][]){
 return outcomeNames.map((name,i)=>({name,color:colors[i],data:[i===2?1:0,...curve.map(v=>v[i])]}))
}

export function Chart({lines,label,max=1,active}:{lines:{name:string;color:string;x?:number[];data:number[]}[];label:string;max?:number;active?:number}){
 const reduced=useReducedMotion()
 const points=new Map<number,Record<string,number>>()
 lines.forEach((series,i)=>series.data.forEach((value,j)=>{
  const x=series.x?.[j] ?? j/Math.max(1,series.data.length-1)
  const row=points.get(x)??{x}
  row['series'+i]=value
  points.set(x,row)
 }))
 return <figure className="onco-graph" aria-label={label}>
  <div className="onco-chart-frame"><ResponsiveContainer width="100%" height="100%" minWidth={0}>
   <LineChart data={[...points.values()].sort((a,b)=>a.x-b.x)} margin={{top:10,right:16,bottom:2,left:0}}>
    <CartesianGrid vertical={false} stroke="#e7edf4" strokeDasharray="3 4"/>
    <XAxis dataKey="x" type="number" domain={[0,1]} ticks={active?[0,1/3,2/3,1]:[0,.25,.5,.75,1]}
     tickFormatter={x=>active?'Day '+Math.round(x*90):Number(x.toFixed(2)).toString()} tick={{fill:'#66758a',fontSize:11}} tickLine={false} axisLine={false}/>
    <YAxis domain={[0,max]} width={46} tickFormatter={y=>active?Math.round(y*100)+'%':Number(y.toFixed(3)).toString()}
     tick={{fill:'#66758a',fontSize:11}} tickLine={false} axisLine={false}/>
    <Tooltip labelFormatter={x=>active?'Day '+Math.round(Number(x)*90):Number(x).toFixed(2)}
     formatter={v=>active?(100*Number(v)).toFixed(1)+'%':Number(v).toFixed(3)} contentStyle={{borderRadius:12,borderColor:'#e7edf4'}}/>
    {active&&<ReferenceLine x={active} stroke="#8da4bd" strokeDasharray="4 4"/>}
    {lines.map((series,i)=><Line key={series.name} name={series.name} dataKey={'series'+i} stroke={series.color}
     strokeWidth={1.7} dot={false} activeDot={{r:4}} connectNulls isAnimationActive={!reduced} animationDuration={450}/>)}
   </LineChart>
  </ResponsiveContainer></div>
  <figcaption>{lines.map(s=><span key={s.name}><i style={{background:s.color}}/>{s.name}</span>)}</figcaption>
 </figure>
}
