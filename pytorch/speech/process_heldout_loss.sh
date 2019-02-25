for((i=0;i<20;i++));
do
    fn=epoch$i.stdout
    grep "held-out loss" -A2 $fn | tail -n 1 | sed 's/ //g' | cut -d':' -f4 | cut -d'l' -f1
done
